import json
import subprocess
import sys


def make(tmp, test_src):
    (tmp / 'sub/stages/1.1-autograd').mkdir(parents=True)
    (tmp / 'hidden/1.1-autograd').mkdir(parents=True)
    (tmp / 'out').mkdir()
    (tmp / 'sub/stages/1.1-autograd/micro.py').write_text(
        'def add(a,b): return a+b\n'
    )
    (tmp / 'hidden/1.1-autograd/test_add.py').write_text(test_src)


def run(tmp, stages='1.1-autograd'):
    subprocess.run(
        [sys.executable, 'image/run.py', '--root', str(tmp), '--stages', stages],
        check=True,
    )
    return json.loads((tmp / 'out/results.json').read_text())


def test_pass(tmp_path):
    make(
        tmp_path,
        'from micro import add\ndef test_add():\n    assert add(2,3)==5\n',
    )
    r = run(tmp_path)['stages'][0]
    assert r['status'] == 'pass' and r['score'] == 1.0


def test_fail_has_message(tmp_path):
    make(
        tmp_path,
        'from micro import add\ndef test_add():\n    assert add(2,3)==6\n',
    )
    r = run(tmp_path)['stages'][0]
    assert r['status'] == 'fail' and r['tests'][0]['message']


def test_missing_stage_is_error(tmp_path):
    make(tmp_path, 'def test_x():\n    pass\n')
    (tmp_path / 'sub/stages/1.1-autograd/micro.py').unlink()
    (tmp_path / 'sub/stages/1.1-autograd').rmdir()
    r = run(tmp_path)['stages'][0]
    assert r['status'] == 'error'


def test_checkpoint_hash_mismatch_fails(tmp_path):
    (tmp_path / 'sub/stages/2.6-t5-finetune').mkdir(parents=True)
    (tmp_path / 'hidden/2.6-t5-finetune').mkdir(parents=True)
    (tmp_path / 'hidden/2.6-t5-finetune/eval.json').write_text(
        json.dumps(
            {
                'inputs': ['hello'],
                'targets': ['bonjour'],
                'min_rouge_l': 0.5,
            }
        )
    )
    (tmp_path / 'artifacts/2.6-t5-finetune').mkdir(parents=True)
    (tmp_path / 'artifacts/2.6-t5-finetune/error.json').write_text(
        json.dumps(
            {
                'reason': 'hash_mismatch',
                'message': 'artifact sha256 does not match manifest',
            }
        )
    )
    r = run(tmp_path, '2.6-t5-finetune')['stages'][0]
    assert r['status'] == 'fail'
    assert r['score'] == 0.0
    assert r['tests'][0]['status'] == 'fail'
    assert 'sha256' in r['tests'][0]['message']


def test_checkpoint_missing_artifact_is_error(tmp_path):
    (tmp_path / 'sub/stages/2.6-t5-finetune').mkdir(parents=True)
    (tmp_path / 'hidden/2.6-t5-finetune').mkdir(parents=True)
    (tmp_path / 'hidden/2.6-t5-finetune/eval.json').write_text(
        json.dumps(
            {
                'inputs': ['hello'],
                'targets': ['bonjour'],
                'min_rouge_l': 0.5,
            }
        )
    )
    r = run(tmp_path, '2.6-t5-finetune')['stages'][0]
    assert r['status'] == 'error'
    assert 'artifact' in r['tests'][0]['message']
