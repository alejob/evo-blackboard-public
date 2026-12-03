import importlib
import importlib.util
import json
from types import SimpleNamespace
import pytest
from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask


def inputs():
    t=ArcTask(task_id='synthetic',train_pairs=[ArcPair(input=[[1]],output=[[2]])],test_input=[[1]],test_output=[[2]])
    u={'model_set':'gemma','part':'natural','problem_id':t.problem_id,'source':'arc1','board':0,
       'posted':[{'grid':[[2]],'rationale':'candidate','confidence':'low','exact':True}]*5,'posted_from':[['bank',i] for i in range(5)]}
    return [u],{t.problem_id:t}


def test_both_arms_preserve_original_prompts_seeds_and_full_long_budget():
    assert importlib.util.find_spec('scripts.cerberos.long_context_gemma') is not None, 'long adapter missing'
    m=importlib.import_module('scripts.cerberos.long_context_gemma')
    from scripts.a40.sequential import seed_parts
    from scripts.a41.long_judge import long_prompt
    from scripts.a42.three_tests import one_context_prompt,one_context_schema
    from scripts.group_structure_evolution import stable_seed
    units,tasks=inputs();jobs=m.plan(units,tasks);u=units[0];t=tasks[u['problem_id']]
    assert len(jobs)==2
    by={j.phase:j for j in jobs}
    assert by['a41'].prompt==long_prompt(t,u['posted'],seed_parts(u))
    assert by['a41'].seed==stable_seed('a41long',*seed_parts(u),'thinking_65536')
    assert by['a42_one_context'].prompt==one_context_prompt(t,u['posted'],seed_parts(u))
    assert by['a42_one_context'].schema==one_context_schema(t)
    assert all(j.payload('gemma')['max_tokens']==65536 for j in jobs)
    assert len({j.namespace for j in jobs})==2


def test_pool_stops_night_admission_without_interrupting_lease():
    m=importlib.import_module('scripts.cerberos.long_context_gemma')
    assert hasattr(m,'ScheduledPool'), 'scheduled resource pool missing'
    now=[10.]
    p=m.ScheduledPool([{'uuid':'base','endpoint':'base','port':1},
                       {'uuid':'night','endpoint':'night','port':2,'admission_until':20.}],clock=lambda:now[0],per_gpu=1)
    with p.lease() as a:
        assert a.uuid=='base'
        with p.lease() as b:
            assert b.uuid=='night'
            now[0]=21.
            assert p.accepting_gpus()==1
        assert p.active['night']==0
    for _ in range(3):
        with p.lease() as a:assert a.uuid=='base'


def test_resume_after_night_cutoff_uses_only_five_helpers_and_six_gpus():
    m=importlib.import_module('scripts.cerberos.long_context_gemma')
    assert hasattr(m,'startup_helpers'), 'time-aware six-GPU resume policy missing'
    manifest={'night_admission_until':20.}
    assert m.startup_helpers(manifest,19.9)==6
    assert m.startup_helpers(manifest,20.)==5
    assert m.startup_helpers(manifest,100.)==5


def session(path,**kwargs):
    from evo_blackboard.experiments.checkpoint import CheckpointSession
    from evo_blackboard.genomes.checkpoint import CheckpointConfig
    return CheckpointSession(path,fingerprint='synthetic-long',phase='long',seed=140001,
        config=CheckpointConfig(wall_time_seconds=100,safety_margin_seconds=1),**kwargs)


def test_both_arm_scores_and_partial_replay_preserve_usage_without_new_calls(tmp_path):
    m=importlib.import_module('scripts.cerberos.long_context_gemma')
    assert hasattr(m,'run'), 'durable long execution missing'
    from evo_blackboard.agents.local_model import CompletionResponse
    us,ts=inputs();jobs=m.plan(us,ts);seen=[]
    def invoke(wire,timeout):
        assert timeout is None and wire.payload['max_tokens']==65536
        seen.append(wire.payload['seed'])
        text=json.dumps({'output':[[2]],'rationale':'r','confidence':'high',
            'assessments':[{'output':[[2]],'rationale':'r'}]*5})
        return CompletionResponse(json.dumps({'choices':[{'message':{'content':text},'finish_reason':'stop'}]}),100,500,'provider',{})
    pool=m.ScheduledPool([{'uuid':'fake','endpoint':'fake','port':1}])
    with session(tmp_path/'cp') as cp:first=m.run(cp,jobs[:1],pool,'gemma',lambda _:None,invoke)
    with session(tmp_path/'cp',resume=True) as cp:all_rows=m.run(cp,jobs,pool,'gemma',lambda _:None,invoke)
    assert len(seen)==2 and all_rows[jobs[0].namespace]==first[jobs[0].namespace]
    assert all(r['exact'] and r['prompt_tokens']==100 and r['completion_tokens']==500 for r in all_rows.values())
    assert all_rows[jobs[1].namespace]['assessment_grids']==[[[2]]]*5


def test_unknown_or_expired_admission_never_retries(tmp_path):
    m=importlib.import_module('scripts.cerberos.long_context_gemma')
    assert hasattr(m,'run'), 'durable long execution missing'
    from evo_blackboard.experiments.checkpoint import UnknownCallOutcome,PauseRequested
    us,ts=inputs();jobs=m.plan(us,ts);seen=[]
    def broken(*a,**k):seen.append(1);raise ConnectionError('synthetic')
    pool=m.ScheduledPool([{'uuid':'fake','endpoint':'fake','port':1}])
    with session(tmp_path/'cp') as cp:
        with pytest.raises(UnknownCallOutcome):m.run(cp,jobs[:1],pool,'gemma',lambda _:None,broken)
    with session(tmp_path/'cp',resume=True) as cp:
        with pytest.raises(UnknownCallOutcome):m.run(cp,jobs,pool,'gemma',lambda _:None,broken)
    assert len(seen)==1
    with session(tmp_path/'closed') as cp:
        cp.control.request_stop('deadline')
        with pytest.raises(PauseRequested):m.run(cp,jobs,pool,'gemma',lambda _:None,broken)
    assert len(seen)==1


def test_long_preflight_keeps_full_output_allowance_and_length_failures(tmp_path):
    m=importlib.import_module('scripts.cerberos.long_context_gemma')
    assert hasattr(m,'preflight'), 'long context preflight missing'
    from evo_blackboard.agents.local_model import CompletionResponse
    us,ts=inputs();jobs=m.plan(us,ts)
    class Tokenizer:
        def apply_chat_template(self,*a,**k):return range(22000)
    r=m.preflight(jobs,Tokenizer(),'gemma',90112)
    assert r['output_budget']==65536 and r['calls_checked']==2 and not r['overflows']
    class TooLong:
        def apply_chat_template(self,*a,**k):return range(30000)
    assert m.preflight(jobs,TooLong(),'gemma',90112)['overflows']
    pool=m.ScheduledPool([{'uuid':'fake','endpoint':'fake','port':1}])
    def invoke(*a,**k):
        return CompletionResponse(json.dumps({'choices':[{'message':{'content':'{"output":[[2]]}'},'finish_reason':'length'}]}),10,65536,'provider',{})
    with session(tmp_path/'length') as cp:rows=m.run(cp,jobs,pool,'gemma',lambda _:None,invoke)
    assert all(r['call_failed'] and not r['exact'] and r['completion_tokens']==65536 for r in rows.values())
    assert all(r['length_out'] for r in rows.values())
