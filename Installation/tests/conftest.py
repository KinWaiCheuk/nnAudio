"""Collect the same tests on the CPU and every visible CUDA device."""

from collections import Counter
from pathlib import Path
import sys

import pytest
import torch

# Import the checkout under test even when pytest starts at the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pytest_addoption(parser):
    parser.addoption(
        "--require-cuda", action="store_true",
        help="Fail the test run if CUDA is unavailable or no CUDA case passes.",
    )


def pytest_configure(config):
    config.nnaudio_cuda = Counter()
    config.addinivalue_line("markers", "cuda_only: needs a CUDA device")
    config.addinivalue_line("markers", "tf32: exercise reduced precision CUDA kernels")
    if config.getoption("--require-cuda", default=False) and not torch.cuda.is_available():
        raise pytest.UsageError("--require-cuda needs a CUDA-enabled PyTorch build and a visible GPU.")


def pytest_generate_tests(metafunc):
    if "device" not in metafunc.fixturenames:
        raise pytest.UsageError("Add a device parameter to " + metafunc.definition.nodeid)

    devices = []
    if not metafunc.definition.get_closest_marker("cuda_only"):
        devices.append(torch.device("cpu"))
    if torch.cuda.is_available():
        devices.extend(torch.device("cuda", i) for i in range(torch.cuda.device_count()))
    if not devices:
        devices.append(pytest.param(torch.device("cuda", 0), marks=pytest.mark.skip(reason="CUDA only")))
    metafunc.parametrize("device", devices, ids=str, indirect=True)


def _set_precision(request, backend, option, value):
    # PyTorch exposes these options dynamically. Restoring them requires a
    # setter even when the attribute isn't present in the backend's __dict__.
    original = getattr(backend, option)
    setattr(backend, option, value)
    request.addfinalizer(lambda: setattr(backend, option, original))


@pytest.fixture
def device(request):
    target = request.param
    torch.manual_seed(1234)
    if target.type == "cuda":
        major, _ = torch.cuda.get_device_capability(target)
        if major < 8 and request.node.callspec.params.get("dtype") == torch.bfloat16:
            pytest.skip("This GPU has no native bfloat16")

        # Use IEEE FP32 for numerical references. Exercise TF32 separately on
        # supported hardware and restore the caller's precision after each test.
        tf32 = request.node.get_closest_marker("tf32") is not None
        matmul = getattr(torch.backends.cuda, "matmul", None)
        if tf32 and (major < 8 or matmul is None):
            pytest.skip("TF32 requires a supporting GPU and PyTorch build")
        # Older matmul backends raise AssertionError on unknown attributes.
        if hasattr(torch.backends, "fp32_precision"):
            precision = "tf32" if tf32 else "ieee"
            _set_precision(request, matmul, "fp32_precision", precision)
            _set_precision(request, torch.backends.cudnn.conv, "fp32_precision", precision)
        elif hasattr(torch.backends.cudnn, "allow_tf32"):
            _set_precision(request, matmul, "allow_tf32", tf32)
            _set_precision(request, torch.backends.cudnn, "allow_tf32", tf32)

    yield target
    if target.type == "cuda":
        # Surface asynchronous failures in the test that launched the work.
        torch.cuda.synchronize(target)


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    # A skip can occur before the fixture runs. Count passes only when the
    # fixture actually delivered a CUDA device and the test body completed.
    target = item.callspec.params["device"] if report.skipped else item.funcargs.get("device")
    if isinstance(target, torch.device) and target.type == "cuda":
        results = item.config.nnaudio_cuda
        if report.passed and report.when == "call":
            results["passed"] += 1
        elif report.skipped:
            results["xfailed" if hasattr(report, "wasxfail") else "skipped"] += 1


def pytest_sessionfinish(session, exitstatus):
    config = session.config
    if (exitstatus == 0 and config.getoption("--require-cuda", default=False)
            and not config.option.collectonly and not config.nnaudio_cuda["passed"]):
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        reporter = config.pluginmanager.get_plugin("terminalreporter")
        if reporter:
            reporter.write_line("--require-cuda was set but no CUDA case passed.", red=True)
