# Contributing to nnAudio

## Test your change

Run `pytest -ra` from `Installation`. Pytest runs shared cases on the CPU and each visible CUDA device. It lists CUDA-only cases as skipped when no GPU is visible. Install `librosa` and `pytest` alongside nnAudio's dependencies if needed.

For CPU-only runs, leave the PR template's hidden `<!-- nnAudio: gpu-not-tested -->` comment in place. You can open the PR as usual.

If you have CUDA, commit your changes and use the report script to run the suite.

```
cd Installation
python tests/gpu_report.py
```

Replace the template comment with the line the script prints. You can include one generated comment per PyTorch version for the same code. Refresh reports when files under `Installation/nnAudio` or `Installation/tests` change. Changes outside those directories need no report.

## Evaluate GPU compatibility

Use the same suite in two separate environments when validating a release or a change to FFT, STFT, CFP or Griffin-Lim.

| Environment | Coverage |
| --- | --- |
| Python 3.8, PyTorch 1.6.0, NumPy below 2, GPU compatible with the [legacy CUDA build](https://pytorch.org/get-started/previous-versions/#v160) | Minimum supported version, `torch.rfft` and the real/imaginary STFT interface |
| Recent PyTorch 2.x with a compatible CUDA build | `torch.fft`, complex STFT, mixed precision and, on supported hardware, BF16 and TF32 |

From `Installation`, run the following command in each environment. It fails if CUDA is unavailable or no GPU case passes. The report counts passed cases, skips and expected failures separately.

```sh
python tests/gpu_report.py --require-cuda
```

For a strict audit, run `pytest --require-cuda --runxfail -ra`. This treats known defects as failures. Ordinary runs use `xfail` only when they reproduce the specific [CQT sign error](https://github.com/KinWaiCheuk/nnAudio/pull/165) or the [CFP backward error](https://github.com/KinWaiCheuk/nnAudio/pull/160). Once the defect is fixed, its assertions run normally.

Use `CUDA_VISIBLE_DEVICES` to limit the devices under test. With multiple GPUs, the parallel tests scatter batches across them and check the result on each possible output device. GitHub's existing build matrix runs on CPUs.

## Review GPU coverage

Run `python Installation/tests/gpu_report.py --list` from the repository root to see open PRs targeting `KinWaiCheuk/nnAudio`'s `master` branch. The command uses public GitHub data and a temporary Git repository. Each PR's **GPU report summary** workflow shows the same status.

The summary distinguishes a matching report from an explicit CPU-only run, a missing report and a stale one. GitHub checks whether the reported code matches the PR. It does not run GPU tests or block a merge over missing coverage.

## Write tests that run on a GPU

Every test needs the shared `device` fixture. Move layers and inputs there with `.to(device)`. The fixture supplies a `torch.device` and handles parametrization. Mark CUDA-specific tests with `@pytest.mark.cuda_only`. Use `@pytest.mark.tf32` for explicit TF32 coverage. Reference comparisons use IEEE float32. See `Installation/tests/test_mel.py` for examples.
