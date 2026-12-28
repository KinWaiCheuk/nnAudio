import pytest
import numpy as np
import torch
from scipy.signal import chirp

from nnAudio.features import MFCC, CFP, Combined_Frequency_Periodicity, STFT
from nnAudio.utils import rfft_fn

sr = 22050
t = np.linspace(0, 1, sr, endpoint=False)
x = torch.tensor(chirp(t, f0=110, f1=4000, t1=1, method="logarithmic"), dtype=torch.float32)


def relative_error(out, ref):
    return ((out.float() - ref).abs().max() / ref.abs().max()).item()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rfft_half(device, dtype):
    # An odd length also exercises CUDA builds with restricted half FFT sizes.
    signal = torch.linspace(-1, 1, 62, device=device).view(2, 31).to(dtype)
    signal.requires_grad_()
    out = rfft_fn(signal)
    ref = rfft_fn(signal.detach().float(), 1, onesided=False).to(dtype)
    assert out.shape == (2, 31, 2)
    assert out.device == signal.device and out.dtype == dtype
    assert torch.equal(out.float(), ref.float())
    out.float().square().mean().backward()
    assert torch.isfinite(signal.grad.float()).all()
    assert signal.grad.float().abs().max() > 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("n_fft", [63, 64])
def test_stft_low_precision_gradient(device, dtype, n_fft):
    opts = dict(n_fft=n_fft, hop_length=13, pad_mode="constant", verbose=False)
    layer = STFT(**opts).to(device).to(dtype)
    reference = STFT(**opts).to(device)
    reference.load_state_dict(layer.state_dict())
    wave = torch.randn(3, 527) * 0.1
    wave[1].zero_()
    wave[2].mul_(1e-3)
    wave = wave.to(device).to(dtype).requires_grad_()
    actual = layer(wave, output_format="Complex")
    expected = reference(wave.detach().float(), output_format="Complex")
    assert actual.device == device and actual.dtype == dtype
    assert torch.isfinite(actual.float()).all()
    assert actual[1].float().abs().max() == 0
    for row in (0, 2):
        assert relative_error(actual[row], expected[row]) < (0.01 if dtype == torch.bfloat16 else 0.002)
    actual.float().square().mean().backward()
    assert wave.grad.device == device and torch.isfinite(wave.grad.float()).all()
    assert wave.grad[0].float().abs().max() > 0
    assert wave.grad[1].float().abs().max() == 0


# full-scale audio overflows the float16 mel power spectrum, so float16 uses a quieter signal
mfcc_cases = [(torch.float16, 0.3, 3e-3), (torch.bfloat16, 1.0, 6e-2)]


def reflection_pad_supported(device, dtype):
    try:
        torch.nn.functional.pad(torch.zeros(1, 1, 2, device=device, dtype=dtype), (1, 1), mode="reflect")
    except RuntimeError as exc:
        if dtype == torch.bfloat16 and "not implemented" in str(exc).lower():
            return False
        raise
    return True


@pytest.mark.parametrize("dtype, amplitude, tolerance", mfcc_cases)
@pytest.mark.parametrize("pad_mode", ["constant", "reflect"])
def test_mfcc_half(device, dtype, amplitude, tolerance, pad_mode):
    # STFT pads half input as is on CUDA (it computes in float32 on CPU), and
    # PyTorch 1.6 has no CUDA bfloat16 kernel for reflection padding.
    if device.type == "cuda" and pad_mode == "reflect" and not reflection_pad_supported(device, dtype):
        pytest.skip(f"PyTorch {torch.__version__} has no {dtype} reflection padding on {device}")
    signal = (x * amplitude).to(device).unsqueeze(0)
    ref = MFCC(sr=sr, pad_mode=pad_mode).to(device)(signal)
    out = MFCC(sr=sr, pad_mode=pad_mode).to(device).to(dtype)(signal.to(dtype))
    assert out.device == device
    assert out.dtype == dtype and out.shape == ref.shape
    assert torch.isfinite(out.float()).all()
    assert relative_error(out, ref) < tolerance


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mfcc_half_silence(device, dtype):
    silence = torch.zeros(1, 8192, device=device)
    layer = MFCC(sr=sr, pad_mode="constant", verbose=False).to(device)
    ref = layer(silence)
    out = layer.to(dtype)(silence.to(dtype))
    assert out.device == device and out.dtype == dtype
    assert torch.isfinite(out.float()).all()
    assert relative_error(out, ref) < 0.01
    assert torch.equal(layer.float()(silence), ref)


# CFP computes in float32, so it must match float32 on the same half-rounded input and buffers
cfp_tolerance = {torch.float16: 1e-3, torch.bfloat16: 8e-3}


def half_and_reference(cls, device, dtype):
    module = cls(fs=sr).to(device).to(dtype)
    reference = cls(fs=sr).to(device)
    reference.load_state_dict({k: v.float() for k, v in module.state_dict().items()})
    signal = x.to(device).to(dtype).unsqueeze(0)
    return module(signal), reference(signal.float())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cfp_half(device, dtype):
    out, ref = half_and_reference(CFP, device, dtype)
    assert out.dtype == dtype and out.shape == ref.shape
    assert torch.isfinite(out.float()).all()
    assert relative_error(out, ref) < cfp_tolerance[dtype]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_combined_frequency_periodicity_half(device, dtype):
    outs, refs = half_and_reference(Combined_Frequency_Periodicity, device, dtype)
    assert len(outs) == len(refs) == 4
    for out, ref in zip(outs, refs):
        assert out.dtype == dtype and out.shape == ref.shape
        assert torch.isfinite(out.float()).all()
        assert relative_error(out, ref) < cfp_tolerance[dtype]
