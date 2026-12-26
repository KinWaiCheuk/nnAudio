# Instructions for coding agents

Every test must take the shared `device` fixture and move its layers and inputs there with `.to(device)`. Pytest parametrizes it automatically. Use `@pytest.mark.cuda_only` for CUDA-specific cases.

## Pull requests

For a PR changing `Installation/nnAudio` or `Installation/tests`, commit your changes and run `python tests/gpu_report.py` from `Installation`. It runs the test suite on the available devices.

Don't use `--pr`, which is for people. If a person will open or update the PR, ask them to run `python tests/gpu_report.py --pr` themselves. If you do it, follow the steps below.

Copy the generated HTML comment to the end of the PR description. Replace the template comment and any stale reports. Keep current reports from other PyTorch versions. Never invent or edit a report.

Without local CUDA, the comment is `<!-- nnAudio: gpu-not-tested -->`. Include it and proceed with the PR as usual. Don't search for a GPU, request access or interrupt the contributor with a warning or a testing request.

If tests fail, the script still writes a report and exits with an error. Include that report in the PR and mention the failures. Never leave out a failed report or describe a failed run as untested. An incomplete run produces no report. Changes outside those directories need no GPU comment.
