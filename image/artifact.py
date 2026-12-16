#!/usr/bin/env python3
"""Fetch and verify a learner's checkpoint archive before the sandboxed run.

The archive is downloaded on the GitHub Actions runner (the only step with
network access), checked against the sha256 in the submission's artifact.json,
and extracted with traversal/symlink guards. Learner code never runs here.
Expected submission errors are reported in <out>/error.json so run.py can turn
them into a failed stage instead of a workflow crash.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

ALLOWED_HOSTS = frozenset({'huggingface.co', 'github.com'})
ALLOWED_REDIRECT_SUFFIXES = ('.huggingface.co', '.hf.co', '.githubusercontent.com')
HEX64 = re.compile(r'^[0-9a-f]{64}$')
MAX_DOWNLOAD_BYTES = 1_500_000_000
MAX_EXTRACT_BYTES = 1_500_000_000
MAX_MEMBERS = 5000


def url_allowed(url: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or '').lower()
        return (
            parsed.scheme == 'https'
            and host in ALLOWED_HOSTS
            and parsed.username is None
            and parsed.password is None
        )
    except Exception:
        return False


def _redirect_allowed(url: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or '').lower()
        return parsed.scheme == 'https' and (
            host in ALLOWED_HOSTS or host.endswith(ALLOWED_REDIRECT_SUFFIXES)
        )
    except Exception:
        return False


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _redirect_allowed(newurl):
            raise urllib.error.URLError('artifact redirect host not allowed')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _opener():
    return urllib.request.build_opener(_SafeRedirectHandler())


def read_manifest(path: Path) -> dict[str, str]:
    try:
        data = json.loads(Path(path).read_text())
    except Exception as exc:
        raise ValueError('artifact.json is not valid JSON') from exc
    if not isinstance(data, dict):
        raise ValueError('artifact.json must be an object')
    url = data.get('url')
    sha = data.get('sha256')
    if not isinstance(url, str) or not url_allowed(url):
        raise ValueError('artifact URL must be an allowed https host')
    if not isinstance(sha, str):
        raise ValueError('artifact.json sha256 must be a hex string')
    sha = sha.lower()
    if not HEX64.fullmatch(sha):
        raise ValueError('artifact.json sha256 must be 64 hex characters')
    return {'url': url, 'sha256': sha}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: Path, expected: str) -> bool:
    expected = expected.lower()
    if not HEX64.fullmatch(expected):
        return False
    return hmac.compare_digest(sha256_file(Path(path)), expected)


def _write_error(out_dir: Path, reason: str, message: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'error.json').write_text(
        json.dumps({'reason': reason, 'message': message[:2000]})
    )


def safe_extract_tar(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    total_bytes = 0
    members = 0
    with tarfile.open(archive, mode='r:*') as tf:
        for member in tf:
            members += 1
            if members > MAX_MEMBERS:
                raise ValueError('archive has too many entries')
            if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                raise ValueError('archive contains a link or special file')
            rel = PurePosixPath(member.name)
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError('archive path escapes destination')
            target = (dest / Path(*rel.parts)).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise ValueError('archive path escapes destination')
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                os.chmod(target, 0o755)
                continue
            if not member.isfile():
                raise ValueError('archive contains an unsupported entry')
            total_bytes += member.size
            if total_bytes > MAX_EXTRACT_BYTES:
                raise ValueError('archive expands beyond the size limit')
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tf.extractfile(member)
            if source is None:
                raise ValueError('archive entry could not be read')
            with source, open(target, 'wb') as out:
                shutil.copyfileobj(source, out)
            os.chmod(target, 0o644)


def _find_model_root(extract_dir: Path) -> Path | None:
    if (extract_dir / 'config.json').is_file():
        return extract_dir
    children = [p for p in extract_dir.iterdir() if p.is_dir()]
    if len(children) == 1 and (children[0] / 'config.json').is_file():
        return children[0]
    return None


def install_archive(archive: Path, expected_sha: str, out_dir: Path) -> bool:
    """Verify + extract an already downloaded archive. Returns True on success."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = out_dir / 'model'
    for stale in (out_dir / 'error.json', model_dir):
        if stale.is_dir():
            shutil.rmtree(stale)
        elif stale.exists():
            stale.unlink()

    if not verify_sha256(archive, expected_sha):
        _write_error(out_dir, 'hash_mismatch', 'artifact sha256 does not match manifest')
        return False

    tmp = Path(tempfile.mkdtemp(prefix='extract-', dir=out_dir))
    try:
        try:
            safe_extract_tar(archive, tmp)
        except Exception as exc:
            _write_error(out_dir, 'extract_error', f'could not extract artifact: {exc}')
            return False
        root = _find_model_root(tmp)
        if root is None:
            _write_error(out_dir, 'extract_error', 'checkpoint archive must contain config.json')
            return False
        if root == tmp:
            try:
                os.replace(tmp, model_dir)
            except OSError:
                shutil.copytree(tmp, model_dir)
        else:
            shutil.move(str(root), str(model_dir))
        _chmod_readable(model_dir)
        return True
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)


def _chmod_readable(path: Path) -> None:
    for root, dirs, files in os.walk(path):
        try:
            os.chmod(root, 0o755)
        except OSError:
            pass
        for name in dirs:
            try:
                os.chmod(os.path.join(root, name), 0o755)
            except OSError:
                pass
        for name in files:
            try:
                os.chmod(os.path.join(root, name), 0o644)
            except OSError:
                pass


def download_url(url: str, dest: Path, max_bytes: int = MAX_DOWNLOAD_BYTES) -> None:
    if not url_allowed(url):
        raise ValueError('artifact URL must be an allowed https host')
    req = urllib.request.Request(url, headers={'User-Agent': 'ml-grader/0.1'})
    total = 0
    with _opener().open(req, timeout=60) as resp, open(dest, 'wb') as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError('artifact exceeds size limit')
            out.write(chunk)


def fetch_manifest(manifest_path: Path, out_dir: Path, downloader=None) -> bool:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        manifest = read_manifest(manifest_path)
    except ValueError as exc:
        _write_error(out_dir, 'invalid_manifest', str(exc))
        return False

    archive = out_dir / 'artifact.archive'
    try:
        try:
            if downloader is None:
                download_url(manifest['url'], archive)
            else:
                downloader(manifest['url'], archive)
        except Exception as exc:
            _write_error(out_dir, 'download_error', f'could not download artifact: {exc}')
            return False
        return install_archive(archive, manifest['sha256'], out_dir)
    finally:
        if archive.exists():
            archive.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    ok = fetch_manifest(Path(args.manifest), Path(args.out))
    print('artifact ready' if ok else 'artifact failed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
