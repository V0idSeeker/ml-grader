import hashlib
import io
import json
import tarfile

import pytest

from image import artifact


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def model_tar(files=None):
    files = files or {
        'config.json': b'{"model_type":"t5"}',
        'weights.bin': b'weights',
    }
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_url_policy():
    assert artifact.url_allowed('https://huggingface.co/me/model/resolve/main/model.tar.gz')
    assert artifact.url_allowed('https://github.com/me/model/releases/download/v1/model.tar.gz')
    assert not artifact.url_allowed('http://huggingface.co/me/model.tar.gz')
    assert not artifact.url_allowed('https://evil.example/model.tar.gz')
    assert not artifact.url_allowed('https://huggingface.co.evil.example/model.tar.gz')
    assert not artifact.url_allowed('file:///etc/passwd')


def test_sha256_verify(tmp_path):
    p = tmp_path / 'archive.tar.gz'
    data = model_tar()
    p.write_bytes(data)
    assert artifact.verify_sha256(p, sha_bytes(data))
    assert not artifact.verify_sha256(p, '0' * 64)


def test_install_archive_rejects_hash_mismatch(tmp_path):
    archive = tmp_path / 'model.tar.gz'
    archive.write_bytes(model_tar())
    out = tmp_path / 'artifact'
    ok = artifact.install_archive(archive, '0' * 64, out)
    assert not ok
    err = json.loads((out / 'error.json').read_text())
    assert err['reason'] == 'hash_mismatch'
    assert not (out / 'model').exists()


def test_install_archive_extracts_model_dir(tmp_path):
    archive = tmp_path / 'model.tar.gz'
    data = model_tar()
    archive.write_bytes(data)
    out = tmp_path / 'artifact'
    assert artifact.install_archive(archive, sha_bytes(data), out)
    assert (out / 'model/config.json').read_text() == '{"model_type":"t5"}'
    assert (out / 'model/weights.bin').read_bytes() == b'weights'
    assert not (out / 'error.json').exists()


def test_install_archive_strips_single_top_level_model_dir(tmp_path):
    archive = tmp_path / 'model.tar.gz'
    data = model_tar({'my-model/config.json': b'{}', 'my-model/weights.bin': b'w'})
    archive.write_bytes(data)
    out = tmp_path / 'artifact'
    assert artifact.install_archive(archive, sha_bytes(data), out)
    assert (out / 'model/config.json').read_text() == '{}'


def test_install_archive_rejects_path_traversal(tmp_path):
    archive = tmp_path / 'model.tar.gz'
    data = model_tar({'../escape.txt': b'bad'})
    archive.write_bytes(data)
    out = tmp_path / 'artifact'
    assert not artifact.install_archive(archive, sha_bytes(data), out)
    assert not (tmp_path / 'escape.txt').exists()
    err = json.loads((out / 'error.json').read_text())
    assert err['reason'] == 'extract_error'


def test_install_archive_rejects_symlink(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tf:
        info = tarfile.TarInfo('config.json')
        info.type = tarfile.SYMTYPE
        info.linkname = '/etc/passwd'
        tf.addfile(info)
    archive = tmp_path / 'model.tar.gz'
    archive.write_bytes(buf.getvalue())
    out = tmp_path / 'artifact'
    assert not artifact.install_archive(archive, sha_bytes(buf.getvalue()), out)
    err = json.loads((out / 'error.json').read_text())
    assert err['reason'] == 'extract_error'


def test_parse_manifest_requires_allowed_https_url_and_hex_sha(tmp_path):
    p = tmp_path / 'artifact.json'
    p.write_text(json.dumps({'url': 'https://huggingface.co/a/b/resolve/main/m.tar.gz', 'sha256': 'a' * 64}))
    m = artifact.read_manifest(p)
    assert m['url'].startswith('https://huggingface.co/')
    p.write_text(json.dumps({'url': 'https://evil.example/m.tar.gz', 'sha256': 'a' * 64}))
    with pytest.raises(ValueError):
        artifact.read_manifest(p)
    p.write_text(json.dumps({'url': 'https://huggingface.co/a/b/resolve/main/m.tar.gz', 'sha256': 'nope'}))
    with pytest.raises(ValueError):
        artifact.read_manifest(p)
