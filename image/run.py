#!/usr/bin/env python3
"""Run hidden tests for each requested stage and write results.json.

Normal stages run pytest (stdlib + pytest). Checkpoint stages (hidden/eval.json)
evaluate the pre-downloaded CPU artifact from /work/artifacts/<id>/.
Results always follow the platform contract; test failures still exit 0.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import checkpoint


def _stage_error(sid: str, name: str, message: str) -> dict:
    return {
        'stage_id': sid,
        'status': 'error',
        'score': 0.0,
        'tests': [{'name': name, 'status': 'error', 'message': message[:2000]}],
    }


def _eval_config_path(hid: Path) -> Path | None:
    for candidate in (hid / 'eval.json', hid / 'hidden' / 'eval.json'):
        if candidate.is_file():
            return candidate
    return None


def _run_checkpoint_stage(sid: str, art: Path, cfg_path: Path) -> dict:
    if not art.is_dir():
        return _stage_error(
            sid, 'artifact', f'artifacts/{sid}/artifact.json not found or artifact was not prepared'
        )
    error_path = art / 'error.json'
    if error_path.is_file():
        try:
            err = json.loads(error_path.read_text())
            reason = str(err.get('reason', 'artifact_error'))
            message = str(err.get('message', 'artifact could not be used'))
        except Exception:
            reason, message = 'artifact_error', 'artifact could not be used'
        if reason == 'hash_mismatch':
            return {
                'stage_id': sid,
                'status': 'fail',
                'score': 0.0,
                'tests': [{'name': 'artifact_hash', 'status': 'fail', 'message': message[:2000]}],
            }
        return _stage_error(sid, 'artifact', message)

    model_dir = art / 'model'
    if not (model_dir / 'config.json').is_file():
        return _stage_error(sid, 'artifact', 'checkpoint model files not found')
    try:
        cfg = checkpoint.load_eval_config(cfg_path)
    except Exception as exc:
        return _stage_error(sid, 'eval_config', f'invalid hidden eval.json: {exc}')
    graded = checkpoint.grade_checkpoint(str(model_dir), cfg)
    return {'stage_id': sid, **graded}


def _parse_junit(xml: Path) -> list[dict]:
    tests: list[dict] = []
    for tc in ET.parse(xml).getroot().iter('testcase'):
        bad = tc.find('failure')
        if bad is None:
            bad = tc.find('error')
        tests.append(
            {
                'name': tc.get('name', '?')[:200],
                'status': 'pass' if bad is None else 'fail',
                'message': '' if bad is None else (bad.get('message') or '')[:2000],
            }
        )
    return tests


def _stage_env(sub: Path) -> dict[str, str]:
    env = {
        'PYTHONPATH': str(sub),
        'PATH': '/usr/local/bin:/usr/bin:/bin',
        'HOME': '/tmp',
        'PYTHONDONTWRITEBYTECODE': '1',
    }
    # The grader image is Linux; on Windows hosts Python needs these to start.
    for key in ('SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP'):
        if os.environ.get(key):
            env[key] = os.environ[key]
    return env


def _run_pytest_stage(
    sid: str, sub: Path, hid: Path, out: Path, timeout: int, root: Path
) -> dict:
    xml = out / f'{sid}.xml'
    try:
        subprocess.run(
            [
                sys.executable,
                '-m',
                'pytest',
                '-q',
                '-p',
                'no:cacheprovider',
                f'--junitxml={xml}',
                str(hid),
            ],
            cwd=sub,
            env=_stage_env(sub),
            timeout=timeout,
            capture_output=True,
        )
    except subprocess.TimeoutExpired:
        return {
            'stage_id': sid,
            'status': 'error',
            'score': 0.0,
            'tests': [
                {
                    'name': 'timeout',
                    'status': 'error',
                    'message': f'tests exceeded {timeout}s',
                }
            ],
        }
    try:
        tests = _parse_junit(xml)
    except Exception:
        return _stage_error(sid, 'pytest', 'pytest did not produce a JUnit report')
    if not tests:
        tests = [{'name': 'collect', 'status': 'error', 'message': 'no tests ran (import error?)'}]
    passed = sum(t['status'] == 'pass' for t in tests)
    status = 'pass' if passed == len(tests) and tests and all(t['status'] != 'error' for t in tests) else 'fail'
    if any(t['status'] == 'error' for t in tests):
        status = 'error'
    return {
        'stage_id': sid,
        'status': status,
        'score': round(passed / len(tests), 4) if tests else 0.0,
        'tests': tests[:200],
    }


def run(root: Path, stages: list[str], timeout: int) -> dict:
    out = root / 'out'
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for sid in stages:
        sub = root / 'sub' / 'stages' / sid
        hid = root / 'hidden' / sid
        if not sub.is_dir() or not hid.is_dir():
            results.append(
                {
                    'stage_id': sid,
                    'status': 'error',
                    'score': 0.0,
                    'tests': [
                        {
                            'name': 'setup',
                            'status': 'error',
                            'message': f'stages/{sid}/ not found in your repo',
                        }
                    ],
                }
            )
            continue
        cfg_path = _eval_config_path(hid)
        if cfg_path is not None:
            art = root / 'artifacts' / sid
            results.append(_run_checkpoint_stage(sid, art, cfg_path))
            continue
        results.append(_run_pytest_stage(sid, sub, hid, out, timeout, root))
    payload = {'version': 1, 'stages': results}
    (out / 'results.json').write_text(json.dumps(payload))
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='/work')
    parser.add_argument('--out', default=None)
    parser.add_argument('--stages', required=True)
    parser.add_argument('--timeout', type=int, default=300)
    args = parser.parse_args(argv)
    root = Path(args.root)
    # --out is accepted for compatibility; results always go to <root>/out.
    stages = [s for s in args.stages.split(',') if s]
    run(root, stages, args.timeout)
    return 0


if __name__ == '__main__':
    sys.exit(main())
