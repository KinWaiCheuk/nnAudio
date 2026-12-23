# Contributing to nnAudio

## Test your change

Run `pytest` from `Installation`. The suite runs on the CPU and adds GPU cases when PyTorch can use CUDA. Install `librosa` and `pytest` alongside nnAudio's dependencies if needed.

For CPU-only runs, leave the PR template's hidden `<!-- nnAudio: gpu-not-tested -->` comment in place. You can open the PR as usual.

If you have CUDA, commit your changes and use the report script to run the suite. The full suite needs at least 1931 MiB of GPU memory.

```
cd Installation
python tests/gpu_report.py
```

Replace the template comment with the line the script prints. If files under `Installation/nnAudio` or `Installation/tests` change, replace the old report with the latest result. Changes outside those directories need no report.

## Review GPU coverage

Run `python Installation/tests/gpu_report.py --list` from the repository root to see open PRs targeting `KinWaiCheuk/nnAudio`'s `master` branch. The command uses public GitHub data and a temporary Git repository. Each PR's **GPU report summary** workflow shows the same status.

The summary distinguishes a matching report from an explicit CPU-only run, a missing report and a stale one. GitHub checks whether the reported code matches the PR. It does not run GPU tests or block a merge over missing coverage.

## Write tests that run on a GPU

Every test needs a `device` parameter, and must move its layers and inputs there with `.to(device)`. Pytest stops with an error if a test has no `device`. `Installation/tests/test_mel.py` has short examples.
