import warnings

import numpy as np
import pytest
import torch
from scipy.signal import chirp
import sys

sys.path.insert(0, "./")
from nnAudio.features import Gammatonegram


sr = 22050
t = np.linspace(0, 1, sr, endpoint=False)
x = torch.tensor(chirp(t, f0=110, f1=4000, t1=1, method="logarithmic"), dtype=torch.float32)


def _is_cpu_autocast_enabled():
    if hasattr(torch, "is_autocast_enabled"):
        try:
            return torch.is_autocast_enabled("cpu")
        except TypeError:
            pass
    if hasattr(torch, "is_autocast_cpu_enabled"):
        return torch.is_autocast_cpu_enabled()
    return False


def _get_cpu_autocast_dtype():
    if hasattr(torch, "get_autocast_dtype"):
        try:
            return torch.get_autocast_dtype("cpu")
        except TypeError:
            pass
    if hasattr(torch, "get_autocast_cpu_dtype"):
        return torch.get_autocast_cpu_dtype()
    return None


def _supported_cpu_autocast_dtypes():
    if not hasattr(torch, "autocast"):
        return []
    supported = []
    for ac_dtype in (torch.float16, torch.bfloat16):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with torch.autocast("cpu", dtype=ac_dtype):
                    if _is_cpu_autocast_enabled() and _get_cpu_autocast_dtype() == ac_dtype:
                        supported.append(ac_dtype)
        except (RuntimeError, TypeError, ValueError):
            pass
    return supported


def test_gammatonegram_float64_input(device):
    # A default (float32) layer should take float64 audio like MelSpectrogram does
    layer = Gammatonegram(sr=sr, verbose=False).to(device)
    signal = x.to(device).unsqueeze(0)
    ref = layer(signal)
    out = layer(signal.double())
    assert out.dtype == torch.float64 and out.shape == ref.shape
    assert torch.allclose(out.float(), ref, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize(
    "dtype,amplitude,tolerance",
    [(torch.float16, 0.3, 5e-3), (torch.bfloat16, 1.0, 6e-2)],
    ids=["float16", "bfloat16"],
)
def test_gammatonegram_half_precision(device, dtype, amplitude, tolerance):
    # PyTorch 1.6-1.12 lack CUDA bfloat16 reflection padding in STFT.
    pad_mode = "constant" if (device.type == "cuda" and dtype == torch.bfloat16) else "reflect"
    layer = Gammatonegram(
        sr=sr, pad_mode=pad_mode, trainable_bins=True, verbose=False
    ).to(device)
    signal = (x * amplitude).to(device).unsqueeze(0)
    half_signal = signal.to(dtype)
    if device.type == "cpu":
        half_signal.requires_grad_()

    out = layer(half_signal)

    assert out.device == device
    assert out.dtype == dtype
    assert torch.isfinite(out.float()).all()

    if device.type == "cpu":
        with torch.no_grad():
            expected = layer(half_signal.detach().float()).to(dtype)
        assert out.shape == expected.shape
        assert torch.equal(out.float(), expected.float())
    else:
        with torch.no_grad():
            ref = layer(signal)
        assert out.shape == ref.shape
        rel_err = ((out.float() - ref).abs().max() / ref.abs().max()).item()
        assert rel_err < tolerance

    out.float().square().mean().backward()
    assert layer.gammatone_basis.grad is not None
    assert layer.gammatone_basis.grad.device == device
    assert torch.isfinite(layer.gammatone_basis.grad.float()).all()
    assert layer.gammatone_basis.grad.float().abs().max() > 0

    if device.type == "cpu":
        assert half_signal.grad is not None
        assert half_signal.grad.device == device
        assert half_signal.grad.dtype == dtype
        assert torch.isfinite(half_signal.grad.float()).all()
        assert half_signal.grad.float().abs().max() > 0

        # CPU computes half inputs in float32, avoiding intermediate power overflow on tonal audio.
        tone = torch.sin(2 * np.pi * 440.0 * torch.linspace(0, 1, sr)).unsqueeze(0).to(dtype)
        with torch.no_grad():
            expected_tone = layer(tone.float()).to(dtype)
            tone_out = layer(tone)
        assert tone_out.device == device
        assert tone_out.dtype == dtype and tone_out.shape == expected_tone.shape
        assert torch.isfinite(tone_out.float()).all()
        assert torch.equal(tone_out.float(), expected_tone.float())

        for ac_dtype in _supported_cpu_autocast_dtypes():
            with torch.autocast("cpu", dtype=ac_dtype):
                with torch.no_grad():
                    ac_out = layer(tone)
                assert _is_cpu_autocast_enabled()
                assert _get_cpu_autocast_dtype() == ac_dtype
            assert not _is_cpu_autocast_enabled()
            assert ac_out.device == device
            assert ac_out.dtype == dtype and ac_out.shape == expected_tone.shape
            assert torch.isfinite(ac_out.float()).all()
            assert torch.equal(ac_out.float(), expected_tone.float())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["float16", "bfloat16"])
def test_gammatonegram_subclass_forward_runs_once(device, dtype):
    class LogGammatonegram(Gammatonegram):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return super().forward(x).float().log1p()

    class ScaledGammatonegram(Gammatonegram):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0

        def forward(self, x, scale):
            self.calls += 1
            return super().forward(x) * scale

    pad_mode = "constant" if (device.type == "cuda" and dtype == torch.bfloat16) else "reflect"
    options = dict(n_fft=128, hop_length=32, pad_mode=pad_mode, verbose=False)
    plain = Gammatonegram(**options).to(device)
    logged = LogGammatonegram(**options).to(device)
    scaled = ScaledGammatonegram(**options).to(device)
    signal = torch.sin(torch.arange(512).float() * 0.2).to(device=device, dtype=dtype)

    with torch.no_grad():
        expected_log = plain(signal).float().log1p()
        actual_log = logged(signal)
    assert logged.calls == 1
    assert actual_log.device == device and actual_log.shape == expected_log.shape
    assert torch.equal(actual_log, expected_log)

    with torch.no_grad():
        expected_scaled = plain(signal) * 2.0
        actual_scaled = scaled(signal, 2.0)
    assert scaled.calls == 1
    assert actual_scaled.device == device and actual_scaled.dtype == dtype
    assert torch.equal(actual_scaled.float(), expected_scaled.float())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["float16", "bfloat16"])
def test_gammatonegram_half_precision_training_steps(device, dtype):
    pad_mode = "constant" if (device.type == "cuda" and dtype == torch.bfloat16) else "reflect"
    layer = Gammatonegram(
        sr=sr, n_fft=512, hop_length=128, n_bins=32,
        pad_mode=pad_mode, trainable_bins=True, verbose=False,
    ).to(device)
    optimizer = torch.optim.SGD(layer.parameters(), lr=1e-2)

    t_batch = torch.linspace(0, 0.25, 4096)
    base = torch.stack([
        torch.sin(2 * np.pi * 220.0 * t_batch),
        torch.sin(2 * np.pi * 440.0 * t_batch),
    ]) * 0.25

    initial_basis = layer.gammatone_basis.detach().clone()
    for _ in range(2):
        optimizer.zero_grad()
        wave = base.to(device=device, dtype=dtype)
        if device.type == "cpu":
            wave.requires_grad_()
        strided = wave[:, ::2]
        assert not strided.is_contiguous()

        out = layer(strided)
        assert out.device == device and out.dtype == dtype
        assert out.shape[0] == 2
        assert torch.isfinite(out.float()).all()

        out.float().square().mean().backward()
        assert layer.gammatone_basis.grad is not None
        assert torch.isfinite(layer.gammatone_basis.grad.float()).all()
        assert layer.gammatone_basis.grad.float().abs().max() > 0
        if device.type == "cpu":
            assert wave.grad is not None
            assert torch.isfinite(wave.grad.float()).all()
            assert wave.grad.float().abs().max() > 0

        optimizer.step()

    assert not torch.equal(layer.gammatone_basis.detach(), initial_basis)


