# Contributing to nnAudio

## Test your change

Run `pytest -ra` from `Installation`. Pytest runs shared cases on the CPU and each visible CUDA device. It lists CUDA-only cases as skipped when no GPU is visible. Install `librosa` and `pytest` alongside nnAudio's dependencies if needed.

For CPU-only runs, leave the PR template's hidden `<!-- nnAudio: gpu-not-tested -->` comment in place. You can open the PR as usual. For changes under `Installation/nnAudio` or `Installation/tests`, the `gpu-report` check stays red until the PR includes a current GPU report without failed tests.

If you have CUDA, commit your changes and use the report script to run the suite.

```
cd Installation
python tests/gpu_report.py --comment-file /tmp/nnAudio-gpu.txt
```

The script saves a report even if tests fail, then exits with an error. Include that report too, so that reviewers can see what failed. Its test names and error types are public, but error messages and tracebacks are left out. An interrupted, filtered or broken run produces no report.

After the run, replace the template comment in the PR description with the entire contents of `/tmp/nnAudio-gpu.txt`. The script also prints the same comment. Keep the full line intact, including the compressed test data. You can include one generated comment per PyTorch version for the same code. Refresh reports when files under `Installation/nnAudio` or `Installation/tests` change. Changes outside those directories need no report.

The comment is hidden in the rendered description but readable by anyone who can view the PR. It includes device names, software versions, test IDs, timings, outcomes, error types and skip or expected-failure reasons. Keep sensitive information out of test parameters and reasons.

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

Use `pytest --require-cuda -ra --durations=15` to see where the suite spends time. The CUDA tests check input and parameter gradients against finite differences, including second derivatives through frozen transforms. They also compare long waveforms with `torch.stft` and resume mixed-precision training from a checkpoint.

Use `CUDA_VISIBLE_DEVICES` to limit the devices under test. Review the skips alongside the pass count.

| Available hardware | Parallel training coverage |
| --- | --- |
| CPU with Gloo, including GitHub's CPU builds | Two DistributedDataParallel (DDP) processes check gradient averaging across uneven batches. |
| One CUDA device with NCCL | Single-process DDP and the single-device DataParallel (DP) path. The two-GPU cases are skipped. |
| Two or more CUDA devices | DP splits batches across GPUs. Two DDP processes use separate GPUs with NCCL. Both compare input and filter gradients, parameter updates and optimizer momentum with a single model trained on the full batch. |

Any unexpected failure is recorded in the report and keeps the `gpu-report` check red. For example, the legacy CQT2010 uneven-hop and trainable VQT tests are blocking checks on both CPU and CUDA.

## Review GPU coverage

Run `python Installation/tests/gpu_report.py --list` from the repository root to see open PRs targeting `KinWaiCheuk/nnAudio`'s `master` branch. The command uses public GitHub data and a temporary Git repository.

For details, open the PR's **Checks** tab, select **gpu-report** and follow the link to the **GPU report summary** run. On the run's **Summary** page, review the device totals, failed tests and expected failures, then expand a test file to compare CPU and GPU results and timings. Under **Artifacts**, download `GPU-report-<PR number>.md`. Older comments with only aggregate counts show those totals until the suite is run again.

Editing the PR description refreshes the check. GitHub validates the contributor's report against the PR's library and test files. The GPU tests run on the contributor's machine. When coverage applies, the check fails for missing, untested, invalid or stale reports, and for any current report with failed tests. A pass on one PyTorch version doesn't hide a failure on another. To block merges on failure, include `gpu-report` in the required status checks for `master`.

## Write tests that run on a GPU

Every test needs the shared `device` fixture. Move layers and inputs there with `.to(device)`. The fixture supplies a `torch.device` and handles parametrization. Mark CUDA-specific tests with `@pytest.mark.cuda_only`. Use `@pytest.mark.tf32` for explicit TF32 coverage. Reference comparisons use IEEE float32. See `Installation/tests/test_mel.py` for examples.
