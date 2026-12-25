# Instructions for coding agents

Every test must take the shared `device` fixture and move its layers and inputs there with `.to(device)`. Pytest parametrizes it automatically. Use `@pytest.mark.cuda_only` for CUDA-specific cases.

## Pull requests

For a PR changing `Installation/nnAudio` or `Installation/tests`, commit your changes and run `python tests/gpu_report.py` from `Installation`. It runs the test suite on the available devices.

Copy the generated HTML comment to the end of the PR description. Replace the template comment and any stale reports. Keep current reports from other PyTorch versions. Never invent or edit a passing report.

Without local CUDA, the comment is `<!-- nnAudio: gpu-not-tested -->`. Include it and proceed with the PR as usual. Don't search for a GPU, request access or interrupt the contributor with a warning or a testing request.

Report actual test failures as usual. Never describe a failed run as untested. Changes outside those directories need no GPU comment.
