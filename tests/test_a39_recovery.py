import hashlib
import json
from pathlib import Path

import pytest

from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.experiments.checkpoint import CheckpointSession, UnknownCallOutcome, read_checkpoint
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.cerberos.a39_recovery import inspect_calls, import_confirmed


def setup_parent(root):
    args=dict(fingerprint='parent',phase='confirm',seed=139001,
        config=CheckpointConfig(wall_time_seconds=100,safety_margin_seconds=1))
    known={'namespace':'test/saved','payload':{'seed':1}}
    missing={'namespace':'test/lost','payload':{'seed':2}}
    with CheckpointSession(root,**args) as cp:
        cp.call(known['namespace'],'completion',request=known,required_seconds=0,
                invoke=lambda:CompletionResponse('{"choices":[]}',2,3,'provider',{}))
        with pytest.raises(UnknownCallOutcome):
            cp.call(missing['namespace'],'completion',request=missing,required_seconds=0,
                    invoke=lambda:(_ for _ in ()).throw(TimeoutError('synthetic')))
    lost=[read_checkpoint(p)['request_hash'] for p in (root/'requests').glob('*/*.json')
          if read_checkpoint(p)['request']['namespace']==missing['namespace']]
    return known,missing,lost


def test_recovery_preserves_known_bytes_and_unknown_originals(tmp_path):
    parent=tmp_path/'parent'; known,missing,lost=setup_parent(parent)
    before={str(p.relative_to(parent)):p.read_bytes() for p in parent.rglob('*.json')}
    audit=inspect_calls(parent,set(lost))
    assert len(audit['known'])==1 and len(audit['missing'])==1
    target=tmp_path/'new'
    args=dict(fingerprint='new',phase='confirm',seed=139001,
        config=CheckpointConfig(wall_time_seconds=100,safety_margin_seconds=1))
    with CheckpointSession(target,**args) as cp:
        import_confirmed(parent,cp,audit)
        assert cp.validate_call(known['namespace'],'completion',request=known)
        assert not cp.validate_call(missing['namespace'],'completion',request=missing)
        saved=cp.call(known['namespace'],'completion',request=known,required_seconds=0,
            invoke=lambda:pytest.fail('known response was sampled again'))
        assert saved.replayed and saved.response.completion_tokens==3
        cp.call(missing['namespace'],'completion',request=missing,required_seconds=0,
            invoke=lambda:CompletionResponse('new replacement',4,5,'provider',{}))
    assert before=={str(p.relative_to(parent)):p.read_bytes() for p in parent.rglob('*.json')}
    assert (parent/'responses'/audit['known'][0]['relative']).read_bytes()==(target/'responses'/audit['known'][0]['relative']).read_bytes()


def test_mismatch_and_corruption_block_recovery(tmp_path):
    parent=tmp_path/'parent'; _,_,lost=setup_parent(parent)
    with pytest.raises(RuntimeError,match='missing set'):
        inspect_calls(parent,set())
    p=next((parent/'responses').glob('*/*.json'))
    p.write_text('{"bad":"checksum"}')
    with pytest.raises(Exception,match='checkpoint'):
        inspect_calls(parent,set(lost))
