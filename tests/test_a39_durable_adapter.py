import json
from types import SimpleNamespace

import pytest

from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from evo_blackboard.experiments.checkpoint import CheckpointSession, PauseRequested, UnknownCallOutcome
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.cerberos.a39_durable import Pool, execute, plan, rows_for
from scripts.cerberos.confirm_from_bank import run
from scripts.group_structure_evolution import FakeModel


def inputs():
    t = ArcTask(task_id='test', train_pairs=[ArcPair(input=[[1]],output=[[2]])],
                test_input=[[1]],test_output=[[2]])
    bank={t.problem_id:[{'grid':[[2]] if i<10 else [[3]],'exact':i<10,'rationale':'r',
        'confidence':'high','source':'curve10','seed':i} for i in range(30)]}
    return t,bank


def test_exact_registered_rows_and_partial_resume(tmp_path):
    t,bank=inputs(); jobs,pools=plan(bank,{'arc1':[t]})
    calls=[]
    expected=run(FakeModel(),bank,[t],reps=10,agents=10,seed=139001,tag=139000,calls=calls)
    by_seed={c['seed']:c for c in calls}
    invoked=[]
    def invoke(job,timeout):
        invoked.append(job.payload['seed']); c=by_seed[job.payload['seed']]
        body={'choices':[{'message':{'content':json.dumps({'output':c['grid']})},'finish_reason':'stop'}],
              'usage':{'prompt_tokens':c['prompt_tokens'],'completion_tokens':c['completion_tokens']}}
        return CompletionResponse(json.dumps(body),c['prompt_tokens'],c['completion_tokens'],'provider',{})
    config=CheckpointConfig(wall_time_seconds=100,safety_margin_seconds=1)
    args=dict(fingerprint='a39',phase='confirm',seed=139001,config=config)
    p=Pool([{'uuid':'synthetic','port':1,'endpoint':'http://127.0.0.1:1'}])
    with CheckpointSession(tmp_path/'cp',**args) as cp:
        execute(cp,jobs[:7],p,'google/gemma-4-31b-it',lambda _:None,invoke)
    with CheckpointSession(tmp_path/'cp',resume=True,**args) as cp:
        records=execute(cp,jobs,p,'google/gemma-4-31b-it',lambda _:None,invoke)
        actual=rows_for(pools,records)['arc1']
        assert actual==expected
        assert len(invoked)==50 and len(set(invoked))==50
        with pytest.raises(Exception,match='another process'):
            with CheckpointSession(tmp_path/'cp',resume=True,**args): pass
    with CheckpointSession(tmp_path/'cp',resume=True,**args) as cp:
        cp.control.request_stop('synthetic deadline')
        # All saved calls remain usable after admission closes.
        execute(cp,jobs,p,'google/gemma-4-31b-it',lambda _:None,invoke)
    assert len(invoked)==50


def test_unknown_request_never_retried(tmp_path):
    t,bank=inputs(); jobs,_=plan(bank,{'arc1':[t]})
    args=dict(fingerprint='a39',phase='confirm',seed=139001,
              config=CheckpointConfig(wall_time_seconds=100,safety_margin_seconds=1))
    attempted=[]
    def broken(job,timeout):
        attempted.append(1); raise ConnectionError('synthetic loss')
    p=Pool([{'uuid':'synthetic','port':1,'endpoint':'http://127.0.0.1:1'}])
    with CheckpointSession(tmp_path/'cp',**args) as cp:
        with pytest.raises(UnknownCallOutcome): execute(cp,jobs[:1],p,'m',lambda _:None,broken)
    with CheckpointSession(tmp_path/'cp',resume=True,**args) as cp:
        with pytest.raises(UnknownCallOutcome): execute(cp,jobs[:1],p,'m',lambda _:None,broken)
    assert len(attempted)==1


def test_deadline_does_not_dispatch(tmp_path):
    t,bank=inputs(); jobs,_=plan(bank,{'arc1':[t]})
    with CheckpointSession(tmp_path/'cp',fingerprint='a39',phase='confirm',seed=139001,
            config=CheckpointConfig(wall_time_seconds=100,safety_margin_seconds=1)) as cp:
        cp.control.request_stop('deadline')
        p=Pool([{'uuid':'synthetic','port':1,'endpoint':'http://127.0.0.1:1'}])
        with pytest.raises(PauseRequested):
            execute(cp,jobs[:1],p,'m',lambda _:None,lambda *a,**k:pytest.fail('dispatched'))


@pytest.mark.parametrize('terminal', ['completed','blocked','paused'])
@pytest.mark.parametrize('prior_readiness', [False,True])
@pytest.mark.parametrize('acknowledge', [False,True])
def test_helper_ignores_prior_launch_and_releases_only_its_current_server(tmp_path,monkeypatch,terminal,prior_readiness,acknowledge):
    import io,time
    import scripts.cerberos.a39_durable as adapter
    now=[time.time()]
    monkeypatch.setattr(adapter.time,'time',lambda:now[0])
    monkeypatch.setenv('SLURM_JOB_ID','synthetic')
    spec={'uuid':'owned','port':1,'endpoint':'http://127.0.0.1:1'}
    monkeypatch.setattr(adapter,'assigned_specs',lambda:[spec])
    proc=SimpleNamespace(pid=123,poll=lambda:None,returncode=0)
    monkeypatch.setattr(adapter,'start_server',lambda *a:(proc,io.StringIO()))
    stopped=[]
    monkeypatch.setattr(adapter,'stop_server',lambda p:stopped.append(p.pid))
    monkeypatch.setattr(adapter.signal,'signal',lambda *a:None)
    class Health:
        status=200
        def __enter__(self):return self
        def __exit__(self,*args):pass
    monkeypatch.setattr(adapter.urllib.request,'urlopen',lambda *a,**k:Health())
    (tmp_path/'helpers').mkdir()
    if prior_readiness:
        (tmp_path/'helpers/0.json').write_text('{"launch_token":"old"}')
        (tmp_path/'helpers/0_released.json').write_text('{"launch_token":"old"}')
    (tmp_path/'status.json').write_text(json.dumps({'stage':terminal,'helper_launches':{'0':'old'}}))
    waits=[]
    def advance(_):
        assert stopped==[]
        waits.append(1)
        assert len(waits)==1, 'unacknowledged helper must not retain GPU until allocation expiry'
        ready=json.loads((tmp_path/'helpers/0.json').read_text())
        assert ready['launch_token']!='old'
        # Only this invocation's readiness acknowledgement may stop it.
        if acknowledge:
            (tmp_path/'status.json').write_text(json.dumps({
                'stage':terminal,'helper_launches':{'0':ready['launch_token']}}))
        else:
            now[0]+=1201
    monkeypatch.setattr(adapter.time,'sleep',advance)
    assert adapter.helper(tmp_path,{'deadline_unix':time.time()+10000},0)==0
    assert waits==[1]
    assert stopped==[123]
    ready=json.loads((tmp_path/'helpers/0.json').read_text())
    released=json.loads((tmp_path/'helpers/0_released.json').read_text())
    assert released['launch_token']==ready['launch_token'] and released['launch_token']!='old'


def test_slurm_physical_id_and_cgroup_local_index_use_same_uuid(monkeypatch):
    import getpass
    import scripts.cerberos.a39_durable as adapter
    monkeypatch.setenv('SLURM_JOB_ID','synthetic')
    monkeypatch.setenv('SLURM_JOB_GPUS','5')
    def output(cmd,**kwargs):
        if cmd[0]=='scontrol':
            return f'UserId={getpass.getuser()}(1) JobState=RUNNING NodeList=cerberos'
        return '0, GPU-dee0b096-9800-8746-23ff-a35d87f51f3e, 0, 0\n'
    monkeypatch.setattr(adapter.subprocess,'check_output',output)
    assert adapter.assigned_specs()==[{'uuid':'GPU-dee0b096-9800-8746-23ff-a35d87f51f3e',
        'port':18515,'endpoint':'http://127.0.0.1:18515/v1/chat/completions'}]


def test_no_per_call_timeout_by_default(tmp_path):
    t,bank=inputs(); jobs,_=plan(bank,{'arc1':[t]})
    seen=[]
    def invoke(job,timeout):
        seen.append(timeout)
        body={'choices':[{'message':{'content':'{"output":[[2]]}'},'finish_reason':'stop'}]}
        return CompletionResponse(json.dumps(body),1,1,'provider',{})
    with CheckpointSession(tmp_path/'cp',fingerprint='timeout',phase='confirm',seed=139001,
            config=CheckpointConfig(wall_time_seconds=100,safety_margin_seconds=1)) as cp:
        execute(cp,jobs[:1],Pool([{'uuid':'fake','port':1,'endpoint':'http://127.0.0.1:1'}]),
                'm',lambda _:None,invoke)
    assert seen==[None]


def test_source_summary_counts_saved_failed_calls_after_resume(tmp_path):
    import scripts.cerberos.a39_durable as adapter
    t,bank=inputs(); other=t.model_copy(update={'task_id':'other'})
    bank[other.problem_id]=bank[t.problem_id]
    jobs,pools=plan(bank,{'arc1':[t],'arc2':[other]})
    args=dict(fingerprint='summary',phase='confirm',seed=139001,
        config=CheckpointConfig(wall_time_seconds=100,safety_margin_seconds=1))
    def invoke(job,timeout):
        # One source has empty completions; the other succeeds.
        failed=job.payload['seed'] in {c.seed for c in jobs if c.source=='arc1'}
        body={'choices':[{'message':{'content':None if failed else '{"output":[[2]]}'},
                          'finish_reason':'stop'}]}
        return CompletionResponse(json.dumps(body),12,7,'provider',{})
    p=Pool([{'uuid':'fake','port':1,'endpoint':'http://127.0.0.1:1'}])
    with CheckpointSession(tmp_path/'cp',**args) as cp:
        records=execute(cp,jobs,p,'m',lambda _:None,invoke)
    with CheckpointSession(tmp_path/'cp',resume=True,**args) as cp:
        saved=execute(cp,jobs,p,'m',lambda _:None,lambda *a,**k:pytest.fail('resampled'))
    assert saved==records
    rows=rows_for(pools,saved)
    assert hasattr(adapter,'source_summary'), 'source summary must report saved failures'
    for label, expected in [('arc1',50),('arc2',0)]:
        calls=[r for (source,*_),r in saved.items() if source==label]
        summary=adapter.source_summary([t],rows[label],calls,{'served_model':'m'},tmp_path)
        assert summary['failed_after_retry']==expected
        assert summary['calls']==50 and summary['pools']==10


@pytest.mark.parametrize('stale', ['completed','released','unknown','foreign'])
def test_readiness_wait_ignores_old_receipts_until_current_helpers_arrive(tmp_path,monkeypatch,stale):
    import getpass,subprocess
    import scripts.cerberos.a39_durable as adapter
    (tmp_path/'helpers').mkdir()
    def receipt(token,job):
        return {'launch_token':token,'job_id':job,'uuid':'GPU-owned','port':1,'endpoint':'local'}
    old=receipt('old','old-job')
    (tmp_path/'helpers/0.json').write_text(json.dumps(old))
    if stale=='released':
        (tmp_path/'helpers/0_released.json').write_text(json.dumps(old))
    def allocation(cmd,**kwargs):
        if cmd[3]=='old-job':
            if stale=='unknown':raise subprocess.CalledProcessError(1,cmd)
            owner='someone-else' if stale=='foreign' else getpass.getuser()
            state='COMPLETED' if stale=='completed' else 'RUNNING'
        else:owner=getpass.getuser();state='RUNNING'
        return f'UserId={owner}(1) JobState={state} NodeList=cerberos'
    monkeypatch.setattr(adapter.subprocess,'check_output',allocation)
    assert hasattr(adapter,'ready_helpers'), 'startup must validate receipts before ending its wait'
    assert adapter.ready_helpers(tmp_path,slots=1) is None
    new=receipt('new','new-job')
    (tmp_path/'helpers/0.json').write_text(json.dumps(new))
    assert adapter.ready_helpers(tmp_path,slots=1)=={'0':new}
