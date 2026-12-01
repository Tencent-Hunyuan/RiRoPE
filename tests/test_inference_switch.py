"""Check that the inference-only control changes config without changing weights."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('stage',[2,3])
def test_switch_preserves_weight_bytes_and_sliding_rope(tmp_path,stage):
    source=tmp_path/'source';source.mkdir()
    config=json.loads((ROOT/f'configs/stage{stage}/index_nope.json').read_text())
    config.update(use_cache=False, _name_or_path="/private/research/checkpoint",
                  _provenance={"base_checkpoint": "/private/research/base"})
    (source/'config.json').write_text(json.dumps(config))
    (source/'model.safetensors').write_bytes(b'unchanged checkpoint shard')
    (source/'tokenizer.json').write_bytes(b'unchanged tokenizer')
    output=tmp_path/'rirope'
    subprocess.run([sys.executable,str(ROOT/'scripts/switch_to_rirope.py'),str(source),str(output)],check=True)
    updated=json.loads((output/'config.json').read_text())
    assert updated['msa_rope_mode']=='rirope'
    assert updated['msa_index_rope'] is False
    assert updated['use_cache'] is True
    assert json.loads((output/'generation_config.json').read_text())['use_cache'] is True
    assert '_provenance' not in updated and '_name_or_path' not in updated
    assert '/private/' not in (output/'inference_switch.json').read_text()
    assert (source/'model.safetensors').read_bytes()==(output/'model.safetensors').read_bytes()
    assert not any(p.is_symlink() for p in output.rglob('*'))
    if stage==3:
        assert updated['rope_parameters']['sliding_attention']==config['rope_parameters']['sliding_attention']
        assert updated['rope_parameters']['full_attention']['rope_type']=='default'
