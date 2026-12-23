import pytest
import torch

# RTX 30-series and newer GPUs use TF32 for convolutions by default. It is less
# precise than float32, and too imprecise for the tolerances in these tests.
if hasattr(torch.backends.cudnn, "allow_tf32"):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def pytest_collection_modifyitems(items):
    cpu_only = sorted({i.nodeid.split("[")[0] for i in items if "device" not in i.fixturenames})
    if cpu_only:
        raise pytest.UsageError(
            "These tests never run on a GPU. Add a `device` parameter, as the other tests do:\n  "
            + "\n  ".join(cpu_only)
        )

    # GPUs older than the RTX 30 series, such as the free T4 on Colab, have no native
    # bfloat16. PyTorch emulates it there, which can fail or be extremely slow.
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8:
        for item in items:
            params = item.callspec.params.values() if hasattr(item, "callspec") else ()
            if "cuda" in item.nodeid and any(value is torch.bfloat16 for value in params):
                item.add_marker(pytest.mark.skip(reason="this GPU has no native bfloat16"))
