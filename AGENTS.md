# Instructions for coding agents

Every test must take the shared `device` fixture and move its layers and inputs there with `.to(device)`. Pytest parametrizes it automatically. Use `@pytest.mark.cuda_only` for CUDA-specific cases.

## Pull requests

### Group related fixes

Put related fixes in one PR, with one commit per bug. Fixes are related if they touch the same module, share a cause or would conflict with each other. CQT and VQT count as one module because they share code. Keep unrelated changes in separate PRs.

Before opening a PR, check the [open ones](https://github.com/KinWaiCheuk/nnAudio/pulls):

- If the contributor already has an open PR for the same module, add your commits to it and update its title and description.
- If someone else's open PR fixes the same bug, don't open another one.
- If someone else's open PR touches the same code for another reason, link it and say what overlaps.

Describe each bug in the PR. Don't open an issue just so that the PR can close it.

### Write the description

- Name the affected layer and the problem in the title.
- Start with the problem as a user would meet it. Use a short example that runs and reflects real use. For instance, show a training loss, not `layer(x).sum().backward()`.
- Say which outputs change with default settings and whether old checkpoints still load.
- Keep it short. Leave out walkthroughs of the diff and lists of test names.

### Add the GPU report

For a PR changing `Installation/nnAudio` or `Installation/tests`, commit your changes and run `python tests/gpu_report.py` from `Installation`. It runs the test suite on the available devices.

Don't use `--pr`, which is for people. If a person will open or update the PR, ask them to run `python tests/gpu_report.py --pr` themselves. If you do it, follow the steps below.

Copy the generated HTML comment to the end of the PR description. Replace any `gpu-not-tested` comment and stale reports. Keep current reports from other PyTorch versions. Never invent or edit a report.

Without local CUDA, the comment is `<!-- nnAudio: gpu-not-tested -->`. Include it and proceed with the PR as usual. Don't search for a GPU, request access or interrupt the contributor with a warning or a testing request.

If tests fail, the script still writes a report and exits with an error. Include that report in the PR and mention the failures. Never leave out a failed report or describe a failed run as untested. An incomplete run produces no report. Changes outside those directories need no GPU comment.
