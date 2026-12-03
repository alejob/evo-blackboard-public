import importlib
import json
from types import SimpleNamespace
import pytest
from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.experiments.checkpoint import CheckpointSession, UnknownCallOutcome, PauseRequested
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.cerberos.a39_durable import Pool

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask


def inputs():
    t = ArcTask(task_id='synthetic', train_pairs=[ArcPair(input=[[1]], output=[[2]])],
                test_input=[[1]], test_output=[[2]])
    return t, [{'grid': [[i]], 'rationale': 'candidate', 'confidence': 'low'} for i in range(5)]


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return list(range(len(messages[0]['content'])))


def test_only_sequential_arm_sees_previous_verdict_and_pays_for_it():
    import importlib.util
    assert importlib.util.find_spec('scripts.cerberos.reviewer_control') is not None, 'reviewer control missing'
    m = importlib.import_module('scripts.cerberos.reviewer_control')
    t, posted = inputs()
    previous = {'grid': [[8]], 'rationale': 'prior-verdict-canary' + 'x'*400,
                'confidence': 'high', 'exact': True, 'hidden_thinking': 'secret'}
    p = m.make_call(t, posted, 'arc1', 0, 'parallel', 1, previous, Tokenizer(), 'gemma')
    s = m.make_call(t, posted, 'arc1', 0, 'sequential', 1, previous, Tokenizer(), 'gemma')
    pp, sp = p.payload('gemma'), s.payload('gemma')
    assert 'prior-verdict-canary' not in p.prompt
    assert 'prior-verdict-canary' in s.prompt
    assert 'secret' not in s.prompt and '"exact"' not in s.prompt
    assert len(p.prompt) + pp['max_tokens'] == len(s.prompt) + sp['max_tokens']
    assert pp['max_tokens'] == 32768 and sp['max_tokens'] < 32768
    assert p.seed != s.seed and p.namespace != s.namespace
    assert m.make_call(t, posted, 'arc1', 0, 'sequential', 0, None, Tokenizer(), 'gemma').prompt == m.make_call(t, posted, 'arc1', 0, 'parallel', 0, None, Tokenizer(), 'gemma').prompt


def session(path, **kwargs):
    return CheckpointSession(path, fingerprint='review-test', phase='review', seed=140001,
        config=CheckpointConfig(wall_time_seconds=100, safety_margin_seconds=1), **kwargs)


def test_partial_chain_replays_same_verdict_without_duplicate_calls(tmp_path):
    m = importlib.import_module('scripts.cerberos.reviewer_control')
    assert hasattr(m, 'execute_arm'), 'durable chain executor missing'
    t, posted = inputs(); u = ('arc1', t, 0, posted)
    pool = Pool([{'uuid': 'fake', 'port': 1, 'endpoint': 'http://127.0.0.1:1'}])
    seen = []
    def invoke(wire, timeout):
        assert timeout is None
        seen.append(wire.payload)
        body = {'choices': [{'message': {'content': json.dumps({'output': [[2]], 'rationale': 'saved-chain-verdict', 'confidence': 'high'})}, 'finish_reason': 'stop'}]}
        return CompletionResponse(json.dumps(body), len(wire.payload['messages'][0]['content']), 10, 'provider', {})
    with session(tmp_path/'cp') as cp:
        first = m.execute_arm(cp, u, 'sequential', pool, Tokenizer(), 'gemma', lambda _: None, invoke, slots=2)
    with session(tmp_path/'cp', resume=True) as cp:
        all_rows = m.execute_arm(cp, u, 'sequential', pool, Tokenizer(), 'gemma', lambda _: None, invoke)
        assert all_rows[:2] == first and len(seen) == 5
        assert 'saved-chain-verdict' in seen[2]['messages'][0]['content']
        cp.control.request_stop('synthetic deadline')
        assert m.execute_arm(cp, u, 'sequential', pool, Tokenizer(), 'gemma', lambda _: None, invoke) == all_rows
        with pytest.raises(PauseRequested):
            m.execute_arm(cp, u, 'parallel', pool, Tokenizer(), 'gemma', lambda _: None, invoke)


def test_unknown_outcome_blocks_before_other_arm_dispatch(tmp_path):
    m = importlib.import_module('scripts.cerberos.reviewer_control')
    assert hasattr(m, 'run'), 'audited runner missing'
    t, posted = inputs(); units = [('arc1', t, 0, posted)]
    pool = Pool([{'uuid': 'fake', 'port': 1, 'endpoint': 'http://127.0.0.1:1'}]); seen = []
    def broken(*a, **k):
        seen.append(1); raise ConnectionError('synthetic loss')
    with session(tmp_path/'cp') as cp:
        with pytest.raises(UnknownCallOutcome):
            m.execute_arm(cp, units[0], 'sequential', pool, Tokenizer(), 'gemma', lambda _: None, broken)
    with session(tmp_path/'cp', resume=True) as cp:
        with pytest.raises(UnknownCallOutcome):
            m.run(cp, units, pool, Tokenizer(), 'gemma', lambda _: None, broken)
    assert len(seen) == 1


def test_paired_analysis_and_reconstruction_use_final_sequential_verdict(tmp_path):
    m = importlib.import_module('scripts.cerberos.reviewer_control')
    assert hasattr(m, 'summarize'), 'paired analysis missing'
    t, posted = inputs(); units = [('arc1', t, 0, posted)]
    pool = Pool([{'uuid': 'fake', 'port': 1, 'endpoint': 'http://127.0.0.1:1'}]); seen=[]
    def invoke(wire, timeout):
        seen.append(1)
        body = {'choices':[{'message':{'content':'{"output":[[2]],"rationale":"fine","confidence":"high"}'},'finish_reason':'stop'}]}
        return CompletionResponse(json.dumps(body), 100, 10, 'provider', {})
    with session(tmp_path/'cp') as cp:
        results = m.run(cp, units, pool, Tokenizer(), 'gemma', lambda _:None, invoke)
    with session(tmp_path/'cp',resume=True) as cp:
        replay = m.run(cp, units, pool, Tokenizer(), 'gemma', lambda _:None, invoke)
    assert results == replay and len(seen) == 10
    rows, summary = m.summarize(units, results, draws=100)
    assert summary['calls'] == 10 and summary['primary']['difference_ci'] == [0.0, 0.0, 0.0]
    assert rows[0]['sequential_final'] and rows[0]['parallel_plurality']
    assert summary['tokens']['parallel'] == summary['tokens']['sequential'] == 550
    assert len(rows) == 1


def test_live_plan_matches_a39_and_contains_no_new_proposals():
    m = importlib.import_module('scripts.cerberos.reviewer_control')
    assert hasattr(m, 'units_from'), 'fixed proposal plan missing'
    t, _ = inputs()
    bank={t.problem_id:[{'grid':[[2]],'rationale':'r','confidence':'low','seed':i,'source':'bank','exact':True} for i in range(20)]}
    units=m.units_from(bank, {'arc1':[t]})
    from scripts.cerberos.a39_durable import plan
    _, a39 = plan(bank, {'arc1':[t]})
    assert len(units) == 10
    assert [u[3] for u in units] == [p[3][:5] for p in a39]


def test_registration_and_preflight_bind_proposals_and_protocol(tmp_path):
    m = importlib.import_module('scripts.cerberos.reviewer_control')
    assert hasattr(m, 'preflight'), 'CPU preflight missing'
    t, posted = inputs(); units = [('arc1', t, 0, posted)]
    report = m.preflight(units, Tokenizer(), 'gemma')
    assert report['planned_calls'] == 10 and not report['overflows']
    assert report['fixed_calls_checked'] == 6
    posted[0]['rationale'] = 'changed input'
    assert report['plan_sha256'] != m.preflight(units, Tokenizer(), 'gemma')['plan_sha256']


def test_context_overflow_never_dispatches_and_corrupt_checkpoint_blocks(tmp_path):
    m = importlib.import_module('scripts.cerberos.reviewer_control')
    t, posted = inputs(); pool = Pool([{'uuid':'fake','port':1,'endpoint':'http://127.0.0.1:1'}])
    class Huge:
        def apply_chat_template(self, *a, **k): return range(40000)
    with session(tmp_path/'overflow') as cp:
        with pytest.raises(ValueError, match='overflow'):
            m.execute_arm(cp, ('arc1',t,0,posted), 'parallel', pool, Huge(), 'gemma', lambda _:None,
                          lambda *a, **k:pytest.fail('must not dispatch'))
    with session(tmp_path/'corrupt') as cp:
        call=m.make_call(t,posted,'arc1',0,'parallel',0,None,Tokenizer(),'gemma')
        cp.save_value(call.namespace,'calls',{'grid':[[2]]},identity=call.identity('gemma'))
        path=next((cp.root/'calls').glob('*/*.json'));data=json.loads(path.read_text());data['payload']['value']['grid']=[[9]];path.write_text(json.dumps(data))
        with pytest.raises(Exception, match='invalid checkpoint'):
            m.run(cp,[('arc1',t,0,posted)],pool,Tokenizer(),'gemma',lambda _:None,
                  lambda *a, **k:pytest.fail('must not dispatch'))
