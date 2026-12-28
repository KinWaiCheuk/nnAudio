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
    with torch.no_grad():
        ref = layer(signal)

    half_signal = signal.to(dtype).requires_grad_()
    out = layer(half_signal)

    assert out.device == device
    assert out.dtype == dtype and out.shape == ref.shape
    assert torch.isfinite(out.float()).all()
    rel_err = ((out.float() - ref).abs().max() / ref.abs().max()).item()
    assert rel_err < tolerance

    out.float().square().mean().backward()
    assert half_signal.grad is not None and half_signal.grad.device == device
    assert torch.isfinite(half_signal.grad.float()).all()
    assert layer.gammatone_basis.grad is not None
    assert torch.isfinite(layer.gammatone_basis.grad.float()).all()
    assert layer.gammatone_basis.grad.float().abs().max() > 0

    if device.type == "cpu" and dtype == torch.float16:
        # CPU computes half inputs in float32, avoiding intermediate power overflow on tonal audio.
        tone = torch.sin(2 * np.pi * 440.0 * torch.linspace(0, 1, sr)).unsqueeze(0)
        with torch.no_grad():
            tone_out = layer(tone.to(dtype))
        assert torch.isfinite(tone_out.float()).all()

