# ml-grader

Sandboxed grader for ML-platform stage submissions.

- `image/run.py` runs hidden pytest suites per stage (or CPU checkpoint
  evaluation when the hidden tests include `eval.json`) and writes
  `results.json` in the platform contract format.
- `image/checkpoint.py` computes ROUGE-L/BLEU and validation loss for CPU
  T5 checkpoints.
- `image/artifact.py` runs on the GitHub Actions runner before the sandbox:
  it downloads the learner's checkpoint archive from an allowlisted HTTPS host,
  verifies sha256, and extracts it with path/link guards.
- `.github/workflows/grade.yml` handles `repository_dispatch` events, clones
  the learner repo, fetches hidden tests and artifacts, runs the image with
  `--network none`, and posts results back with OIDC.
- `.github/workflows/image.yml` builds and pushes
  `ghcr.io/<owner>/ml-grader-py:grader-vX.Y.Z` on `grader-v*` tags.

Run tests locally:

```bash
python -m pytest tests -q
```
