import json

import pytest

from image import checkpoint


def config(**overrides):
    base = {
        'inputs': ['the cat sat on the mat'],
        'targets': ['the cat sat on the mat'],
        'min_rouge_l': 0.8,
        'min_bleu': 0.5,
        'max_loss': 2.0,
        'max_input_tokens': 64,
        'max_new_tokens': 32,
    }
    base.update(overrides)
    return base


def predictor(predictions, loss=0.5):
    def run(model_dir, cfg):
        return predictions, loss

    return run


def test_rouge_l_perfect_and_partial():
    assert checkpoint.rouge_l('the cat sat', 'the cat sat') == pytest.approx(1.0)
    assert checkpoint.rouge_l('the cat ran', 'the cat sat') == pytest.approx(2 / 3)
    assert checkpoint.rouge_l('dog', 'the cat sat') == 0.0
    assert checkpoint.rouge_l('', 'the cat sat') == 0.0


def test_bleu_perfect_is_one_and_no_overlap_is_zero():
    assert checkpoint.bleu('the cat sat on the mat', 'the cat sat on the mat') == pytest.approx(1.0)
    assert checkpoint.bleu('dog', 'the cat sat on the mat') == 0.0


def test_below_threshold_rouge_fails():
    result = checkpoint.grade_checkpoint(
        '/unused',
        config(min_bleu=0.0, max_loss=None, min_rouge_l=0.8),
        predictor=predictor(['dog'], loss=0.5),
    )
    assert result['status'] == 'fail'
    assert result['score'] < 1.0
    tests = {t['name']: t for t in result['tests']}
    assert tests['hidden_rouge_l']['status'] == 'fail'
    assert 'ROUGE-L' in tests['hidden_rouge_l']['message']


def test_good_checkpoint_passes():
    result = checkpoint.grade_checkpoint(
        '/unused',
        config(),
        predictor=predictor(['the cat sat on the mat'], loss=0.5),
    )
    assert result['status'] == 'pass'
    assert result['score'] == 1.0
    assert all(t['status'] == 'pass' for t in result['tests'])


def test_diverging_loss_fails():
    result = checkpoint.grade_checkpoint(
        '/unused',
        config(max_loss=2.0),
        predictor=predictor(['the cat sat on the mat'], loss=9.0),
    )
    assert result['status'] == 'fail'
    tests = {t['name']: t for t in result['tests']}
    assert tests['hidden_loss']['status'] == 'fail'


def test_missing_bleu_or_loss_thresholds_skip_those_checks():
    result = checkpoint.grade_checkpoint(
        '/unused',
        config(min_bleu=None, max_loss=None),
        predictor=predictor(['the cat sat on the mat'], loss=9.0),
    )
    assert result['status'] == 'pass'
    names = {t['name'] for t in result['tests']}
    assert 'hidden_rouge_l' in names
    assert 'hidden_bleu' not in names
    assert 'hidden_loss' not in names


def test_load_eval_config_rejects_mismatched_lengths(tmp_path):
    p = tmp_path / 'eval.json'
    p.write_text(json.dumps({'inputs': ['a', 'b'], 'targets': ['a'], 'min_rouge_l': 0.1}))
    with pytest.raises(ValueError):
        checkpoint.load_eval_config(p)
