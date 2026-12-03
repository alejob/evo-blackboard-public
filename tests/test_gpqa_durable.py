import json

import pytest

from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.experiments.checkpoint import CheckpointSession, PauseRequested, UnknownCallOutcome
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.cerberos.a39_durable import Pool
from scripts.gpqa.durable_solo import jobs_for, run, final_summary
from scripts.gpqa.solo_gpqa import FakeModel, one_call, stable_seed, summarize


def questions():
    return [{'qid':f'synthetic-{i}','domain':'made-up','question':'Synthetic private canary?',
             'choices':dict(A='one',B='two',C='three',D='four'),'correct':'B'} for i in range(3)]


def session(path,**kwargs):
    return CheckpointSession(path,fingerprint='synthetic',phase='solo',seed=131001,
        config=CheckpointConfig(wall_time_seconds=100,safety_margin_seconds=1),**kwargs)


def test_partial_replay_matches_original_scoring_without_extra_calls(tmp_path):
    qs=questions(); jobs=jobs_for(qs,'gemma'); seen=[]; fake=FakeModel()
    def invoke(wire,timeout):
        assert timeout is None
        p=wire.payload;seen.append(p['seed'])
        j=next(j for j in jobs if j.payload['seed']==p['seed'])
        text,pt,ct=fake.answer(j.question,p['messages'][0]['content'],p['seed'])
        b={'choices':[{'message':{'content':text},'finish_reason':'stop'}],
           'usage':{'prompt_tokens':pt,'completion_tokens':ct}}
        return CompletionResponse(json.dumps(b),pt,ct,'provider',{})
    pool=Pool([{'uuid':'fake','port':1,'endpoint':'http://127.0.0.1:1'}])
    with session(tmp_path/'cp') as cp:run(cp,jobs[:5],pool,lambda _:None,invoke)
    with session(tmp_path/'cp',resume=True) as cp:
        results=run(cp,jobs,pool,lambda _:None,invoke)
    expected={(q['qid'],k):one_call(fake,q,stable_seed('gpqa-solo',131001,q['qid'],k),k,[],retries=0)
              for q in qs for k in range(8)}
    assert summarize(qs,results,8)==summarize(qs,expected,8)
    assert len(seen)==24 and len(set(seen))==24
    per,summ=final_summary(qs,results,{'served_model':'gemma'})
    assert summ['calls']==24 and len(per)==3
    public=json.dumps([per,summ,list(results.values())])
    assert 'Synthetic private canary' not in public and 'one' not in json.dumps(per)


def test_unknown_outcome_and_deadline_block_new_inference(tmp_path):
    j=jobs_for(questions()[:1],'gemma')[:1]
    p=Pool([{'uuid':'fake','port':1,'endpoint':'http://127.0.0.1:1'}]);seen=[]
    def broken(*args,**kwargs):seen.append(1);raise TimeoutError('synthetic')
    with session(tmp_path/'unknown') as cp:
        with pytest.raises(UnknownCallOutcome):run(cp,j,p,lambda _:None,broken)
    with session(tmp_path/'unknown',resume=True) as cp:
        with pytest.raises(UnknownCallOutcome):run(cp,j,p,lambda _:None,broken)
    assert len(seen)==1
    with session(tmp_path/'deadline') as cp:
        cp.control.request_stop('deadline')
        with pytest.raises(PauseRequested):run(cp,j,p,lambda _:None,broken)
    assert len(seen)==1


def test_parseable_length_terminated_answers_fail_with_real_usage_and_replay(tmp_path):
    qs=questions()[:1]; jobs=jobs_for(qs,'gemma'); seen=[]
    pool=Pool([{'uuid':'fake','port':1,'endpoint':'http://127.0.0.1:1'}])
    def invoke(wire,timeout):
        seen.append(wire.payload['seed'])
        body={'choices':[{'message':{'content':'{"answer":"B"}'},'finish_reason':'length'}]}
        return CompletionResponse(json.dumps(body),123,32768,'provider',{})
    with session(tmp_path/'length') as cp:
        results=run(cp,jobs,pool,lambda _:None,invoke)
    for row in results.values():
        assert row['call_failed'] and not row['correct'] and row['answer'] is None
        assert row['length_out'] and row['prompt_tokens']==123 and row['completion_tokens']==32768
    _, summary=final_summary(qs,results,{'served_model':'gemma'})
    assert summary['failed_after_retry']==8 and summary['length_outs']==8
    assert summary['all']['solo_rate']==0 and summary['completion_tokens']==8*32768
    with session(tmp_path/'length',resume=True) as cp:
        assert run(cp,jobs,pool,lambda _:None,invoke)==results
    assert len(seen)==8


def test_preparer_overlays_and_hashes_matching_shared_helper(tmp_path,monkeypatch,capsys):
    import hashlib,sys
    import scripts.a16_cerberos.runtime as runtime
    import scripts.gpqa.prepare_durable as prepare
    import scripts.gpqa.solo_gpqa as solo
    parent=tmp_path/'parent'; source=parent/'source'
    (source/'scripts/gpqa').mkdir(parents=True)
    (source/'scripts/cerberos').mkdir()
    key='scripts/cerberos/a39_durable.py'
    (source/key).write_text('historical helper: do not retain in new deployment')
    (parent/'.venv').mkdir()
    for name in ('weights_receipt.json','requirements.lock.txt'):(parent/name).write_text('{}')
    old={k:'synthetic' for k in ('model_repo','model_path','served_model','revision','vllm_version',
        'server_args','max_model_len','decoding','runtime_sha256')}
    old['source_sha256']={key:'historical'}
    (parent/'manifest.json').write_text(json.dumps(old))
    data=tmp_path/'data.csv';data.write_text('synthetic private dataset')
    official='41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305'
    provenance=tmp_path/'provenance.json'
    provenance.write_text(json.dumps({'sha256':official,'revision':'synthetic'}))
    overlay=tmp_path/'overlay';overlay.mkdir()
    for name in ('durable_solo.py','prepare_durable.py','a39_durable.py'):
        (overlay/name).write_text('matching-current-'+name)
    real_sha=runtime.sha256
    monkeypatch.setattr(runtime,'sha256',lambda p:official if p==data else real_sha(p))
    monkeypatch.setattr(runtime,'verify_files',lambda *a,**k:None)
    monkeypatch.setattr(solo,'load_questions',lambda *a:questions()*66)
    root=tmp_path/'new'
    monkeypatch.setattr(sys,'argv',['prepare','--parent',str(parent),'--root',str(root),
        '--data',str(data),'--overlay',str(overlay),'--provenance',str(provenance)])
    prepare.main();capsys.readouterr()
    assert (root/'source'/key).read_bytes()==(overlay/'a39_durable.py').read_bytes()
    manifest=json.loads((root/'manifest.json').read_text())
    assert manifest['source_sha256'][key]==hashlib.sha256((overlay/'a39_durable.py').read_bytes()).hexdigest()
    assert (source/key).read_text()=='historical helper: do not retain in new deployment'
