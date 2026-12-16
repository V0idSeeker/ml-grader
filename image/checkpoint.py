"""CPU checkpoint evaluation for artifact stages (2.6-t5-finetune).

Hidden eval.json supplies the inputs, references and thresholds. The model is
loaded from the pre-downloaded local artifact directory with no network access.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

DEFAULT_MAX_INPUT_TOKENS = 128
DEFAULT_MAX_NEW_TOKENS = 48
DEFAULT_BATCH_SIZE = 8


def _tokens(text: str) -> list[str]:
    return re.findall(r'[^\W_]+|[^\w\s]', text.casefold(), flags=re.UNICODE)


def _lcs(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_l(prediction: str, target: str) -> float:
    p = _tokens(prediction)
    t = _tokens(target)
    if not p or not t:
        return 0.0
    lcs = _lcs(p, t)
    if lcs == 0:
        return 0.0
    precision = lcs / len(p)
    recall = lcs / len(t)
    return 2 * precision * recall / (precision + recall)


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


def bleu(prediction: str, target: str, max_n: int = 4) -> float:
    p = _tokens(prediction)
    t = _tokens(target)
    if not p or not t:
        return 0.0
    order = min(max_n, len(p))
    log_sum = 0.0
    for n in range(1, order + 1):
        pred_counts = _ngrams(p, n)
        target_counts = _ngrams(t, n)
        matches = sum(min(c, target_counts[g]) for g, c in pred_counts.items())
        total = sum(pred_counts.values())
        if total == 0 or matches == 0:
            return 0.0
        log_sum += math.log(matches / total)
    brevity = 1.0 if len(p) > len(t) else math.exp(1 - len(t) / len(p))
    return brevity * math.exp(log_sum / order)


def _number(value, name: str, *, minimum=None, maximum=None, allow_none=False):
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    if minimum is not None and value < minimum:
        raise ValueError(f'{name} must be >= {minimum}')
    if maximum is not None and value > maximum:
        raise ValueError(f'{name} must be <= {maximum}')
    return float(value)


def _positive_int(value, name: str, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f'{name} must be a positive integer')
    return value


def load_eval_config(path: Path) -> dict:
    path = Path(path)
    try:
        data = json.loads(path.read_text())
    except Exception as exc:
        raise ValueError('eval.json is not valid JSON') from exc
    if not isinstance(data, dict):
        raise ValueError('eval.json must be an object')
    inputs = data.get('inputs')
    targets = data.get('targets')
    if not isinstance(inputs, list) or not isinstance(targets, list):
        raise ValueError('eval.json inputs and targets must be lists')
    if not inputs or len(inputs) != len(targets):
        raise ValueError('eval.json inputs and targets must be non-empty and equal length')
    if not all(isinstance(x, str) for x in inputs) or not all(isinstance(x, str) for x in targets):
        raise ValueError('eval.json inputs and targets must be strings')
    if 'min_rouge_l' not in data:
        raise ValueError('eval.json requires min_rouge_l')
    return {
        'inputs': inputs,
        'targets': targets,
        'min_rouge_l': _number(data.get('min_rouge_l'), 'min_rouge_l', minimum=0.0, maximum=1.0),
        'min_bleu': _number(data.get('min_bleu'), 'min_bleu', minimum=0.0, maximum=1.0, allow_none=True),
        'max_loss': _number(data.get('max_loss'), 'max_loss', minimum=0.0, allow_none=True),
        'max_input_tokens': _positive_int(
            data.get('max_input_tokens'), 'max_input_tokens', DEFAULT_MAX_INPUT_TOKENS
        ),
        'max_new_tokens': _positive_int(
            data.get('max_new_tokens'), 'max_new_tokens', DEFAULT_MAX_NEW_TOKENS
        ),
        'batch_size': _positive_int(data.get('batch_size'), 'batch_size', DEFAULT_BATCH_SIZE),
    }


def _encode(tokenizer, texts, max_length: int):
    enc = tokenizer(
        texts,
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=max_length,
        return_token_type_ids=False,
    )
    return {'input_ids': enc['input_ids'], 'attention_mask': enc['attention_mask']}


def _encode_targets(tokenizer, texts, max_length: int):
    enc = tokenizer(
        text_target=texts,
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=max_length,
        return_token_type_ids=False,
    )
    return enc


def generate_predictions(model_dir: str, cfg: dict) -> tuple[list[str], float]:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, local_files_only=True)
    model.eval()
    inputs = cfg['inputs']
    targets = cfg['targets']
    batch_size = cfg['batch_size']

    total_loss = 0.0
    total = 0
    for start in range(0, len(inputs), batch_size):
        batch_in = inputs[start : start + batch_size]
        batch_tgt = targets[start : start + batch_size]
        enc = _encode(tokenizer, batch_in, cfg['max_input_tokens'])
        labels_tok = _encode_targets(
            tokenizer, batch_tgt, max(1, cfg['max_new_tokens'])
        )
        labels = labels_tok.input_ids.masked_fill(labels_tok.attention_mask == 0, -100)
        with torch.no_grad():
            out = model(**enc, labels=labels)
        n = len(batch_in)
        total_loss += float(out.loss.item()) * n
        total += n
    loss = total_loss / total if total else float('nan')

    predictions: list[str] = []
    for start in range(0, len(inputs), batch_size):
        enc = _encode(tokenizer, inputs[start : start + batch_size], cfg['max_input_tokens'])
        with torch.no_grad():
            generated = model.generate(
                **enc,
                max_new_tokens=cfg['max_new_tokens'],
                num_beams=1,
                do_sample=False,
            )
        predictions.extend(
            text.strip() for text in tokenizer.batch_decode(generated, skip_special_tokens=True)
        )
    return predictions, loss


def _error_result(message: str) -> dict:
    return {
        'status': 'error',
        'score': 0.0,
        'tests': [{'name': 'model_eval', 'status': 'error', 'message': message[:2000]}],
    }


def grade_checkpoint(model_dir: str, cfg: dict, predictor=None) -> dict:
    try:
        if predictor is None:
            predictions, loss = generate_predictions(model_dir, cfg)
        else:
            predictions, loss = predictor(model_dir, cfg)
    except Exception as exc:
        return _error_result(f'checkpoint evaluation failed: {type(exc).__name__}: {exc}')

    targets = cfg['targets']
    if not isinstance(predictions, list) or len(predictions) != len(targets):
        return _error_result('checkpoint evaluation returned the wrong number of predictions')
    if not all(isinstance(p, str) for p in predictions):
        return _error_result('checkpoint evaluation returned a non-string prediction')

    tests: list[dict] = []
    rouge_mean = sum(rouge_l(p, t) for p, t in zip(predictions, targets)) / len(targets)
    rouge_ok = rouge_mean >= cfg['min_rouge_l']
    tests.append(
        {
            'name': 'hidden_rouge_l',
            'status': 'pass' if rouge_ok else 'fail',
            'message': f'mean ROUGE-L {rouge_mean:.4f} (min {cfg["min_rouge_l"]:.4f})',
        }
    )

    if cfg.get('min_bleu') is not None:
        bleu_mean = sum(bleu(p, t) for p, t in zip(predictions, targets)) / len(targets)
        bleu_ok = bleu_mean >= cfg['min_bleu']
        tests.append(
            {
                'name': 'hidden_bleu',
                'status': 'pass' if bleu_ok else 'fail',
                'message': f'mean BLEU {bleu_mean:.4f} (min {cfg["min_bleu"]:.4f})',
            }
        )

    if cfg.get('max_loss') is not None:
        loss_ok = (
            not isinstance(loss, bool)
            and isinstance(loss, (int, float))
            and math.isfinite(loss)
            and float(loss) <= cfg['max_loss']
        )
        if isinstance(loss, (int, float)) and not isinstance(loss, bool) and math.isfinite(loss):
            loss_msg = f'hidden loss {float(loss):.4f} (max {cfg["max_loss"]:.4f})'
        else:
            loss_msg = 'hidden loss is not finite'
        tests.append(
            {
                'name': 'hidden_loss',
                'status': 'pass' if loss_ok else 'fail',
                'message': loss_msg,
            }
        )

    passed = sum(t['status'] == 'pass' for t in tests)
    return {
        'status': 'pass' if passed == len(tests) else 'fail',
        'score': round(passed / len(tests), 4) if tests else 0.0,
        'tests': tests,
    }
