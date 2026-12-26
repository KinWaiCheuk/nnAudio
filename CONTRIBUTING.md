# Contributing to nnAudio

## Plan your pull request

Put related fixes to the same module in one PR, with one commit per bug. They are easier to review together, and separate commits keep each fix easy to follow. Keep unrelated changes in separate PRs. Before you start, check the [open PRs](https://github.com/KinWaiCheuk/nnAudio/pulls) for work on the same code.

## Test your change

Run `pytest -ra` from `Installation`. Pytest runs shared cases on the CPU and each visible CUDA device. It lists CUDA-only cases as skipped when no GPU is visible. Install `librosa` and `pytest` alongside nnAudio's dependencies if needed.

If you have a CUDA GPU, commit your changes to a new branch and run this instead:

```
cd Installation
python tests/gpu_report.py --pr
```

To choose the PR title yourself:

```
python tests/gpu_report.py --pr --title "Your PR title"
```

Either command runs the suite, pushes your branch to `origin` and opens a PR to `master` with the hidden GPU report already in the description. The rest comes from your commits:

| | One commit | Several commits |
| --- | --- | --- |
| Title without `--title` | The commit's title | The first commit's title |
| Description | The rest of the commit message | A list of all commit titles |

Use `--title` when the first commit's title doesn't describe the whole PR. You can edit the title and description on GitHub afterwards.

After more commits, run `python tests/gpu_report.py --pr` again. It pushes them and updates the report, but keeps the PR's title and text. `--title` only applies to a new PR. If tests fail, it asks before pushing. An interrupted, filtered or broken run produces no report.

`--pr` needs the one-time setup below.

For changes under `Installation/nnAudio` or `Installation/tests`, the check stays red until the PR includes a current report without failed tests. Run the command again whenever files there change. Other changes need no report. Without a CUDA GPU, you can still open the PR as usual.

You can include one report per PyTorch version for the same code. `--pr` keeps current reports from other versions and replaces the rest.

Without `gh`, or on a borrowed GPU, leave out `--pr`. The script then prints the report as a hidden HTML comment. Paste the full line into the PR description, including the compressed test data.

Anyone who can view the PR can read the report. It includes device names, software versions, test IDs, timings, outcomes, error types and skip or expected-failure reasons. Error messages and tracebacks are left out. Keep sensitive information out of test parameters and reasons.

### Set up `--pr` once per computer

Only people who want to use `--pr` need this. It lets the script push your branch and open the PR under your own GitHub account.

1. Install GitHub's [gh tool](https://cli.github.com). In a conda environment, you can use `conda install -c conda-forge gh`.
2. Run `gh auth login`. Choose **GitHub.com**, then **HTTPS**, answer **yes** to authenticating Git and log in with your browser.
3. If you can't push to `KinWaiCheuk/nnAudio`, work from your own fork. `gh repo fork KinWaiCheuk/nnAudio --clone` creates and downloads one, with `origin` pointing to your fork.

To check the setup, run `gh auth status` and `git remote -v`. The script also checks your login and push access before it starts the tests.

| Who | What to do |
| --- | --- |
| You have a CUDA GPU and want one command | Do this setup once, then use `--pr` |
| You have a CUDA GPU but don't want `gh` | Run `python tests/gpu_report.py` and paste the result into the PR description |
| You have no CUDA GPU | Open the PR as usual. `gpu-report` stays red until the PR has a GPU report |
| You're a coding agent | Follow [AGENTS.md](AGENTS.md) |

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

Any unexpected failure is recorded in the report and keeps the `gpu-report` check red.

## Review GPU coverage

Run `python Installation/tests/gpu_report.py --list` from the repository root to see open PRs targeting `KinWaiCheuk/nnAudio`'s `master` branch. The command uses public GitHub data and a temporary Git repository.

For details, open the PR's **Checks** tab, select **gpu-report** and follow the link to the **GPU report summary** run. On the run's **Summary** page, review the device totals, failed tests and expected failures, then expand a test file to compare CPU and GPU results and timings. Under **Artifacts**, download `GPU-report-<PR number>.md`. Older comments with only aggregate counts show those totals until the suite is run again.

Pushing a commit or editing the PR description refreshes the check. If the report is missing or outdated, the check waits up to two minutes for a new one before it fails. GitHub validates the contributor's report against the PR's library and test files. The GPU tests run on the contributor's machine. When coverage applies, the check fails for missing, untested, invalid or stale reports, and for any current report with failed tests. A pass on one PyTorch version doesn't hide a failure on another. To block merges on failure, include `gpu-report` in the required status checks for `master`.

## Write tests that run on a GPU

Every test needs the shared `device` fixture. Move layers and inputs there with `.to(device)`. The fixture supplies a `torch.device` and handles parametrization. Mark CUDA-specific tests with `@pytest.mark.cuda_only`. Use `@pytest.mark.tf32` for explicit TF32 coverage. Reference comparisons use IEEE float32. See `Installation/tests/test_mel.py` for examples.
