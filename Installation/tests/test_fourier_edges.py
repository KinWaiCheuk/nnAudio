"""Independent Fourier references for boundaries and for both torch FFT APIs."""

import numpy as np
import pytest
import torch

from nnAudio.features import STFT, iSTFT
from nnAudio.utils import rfft_fn


@pytest.mark.parametrize("size", [1, 7, 16, 31, 64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fft_and_parseval_gradient(device, size, dtype):
    # Non-contiguous, with a batch and an extra dimension before the FFT axis.
    x = torch.randn(2, 3, 2 * size, dtype=dtype).to(device)[..., ::2].requires_grad_()
    fft = rfft_fn(x)
    assert fft.device == device and fft.dtype == dtype
    assert fft.shape == (2, 3, size, 2)
    ref = np.fft.fft(x.detach().cpu().numpy(), axis=-1)
    tol = 5e-6 if dtype == torch.float32 else 1e-12
    np.testing.assert_allclose(fft.detach().cpu(), np.stack([ref.real, ref.imag], -1),
                               rtol=tol, atol=tol)
    # For an unnormalised full FFT, sum(abs(FFT(x))**2) = size * sum(x**2).
    fft.square().sum().backward()
    assert x.grad.device == device
    assert torch.allclose(x.grad, 2 * size * x, rtol=tol, atol=tol * size)


@pytest.mark.parametrize("size,win,hop,length,center,pad", [
    (31, 20, 7, 1, True, "constant"),    # single sample
    (32, 32, 8, 17, True, "reflect"),   # just longer than the padding
    (63, 63, 13, 63, False, "constant"),  # a single unpadded frame
    (64, 35, 11, 171, False, "constant"),
    (63, 36, 17, 170, True, "reflect"),
    (64, 64, 16, 161, True, "constant"),
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_stft_boundary_frames(device, size, win, hop, length, center, pad, dtype):
    # Compare each frame with NumPy instead of relying on a round trip in which
    # a matching sign, padding or scaling error in the inverse could cancel.
    x = torch.zeros(4, length, dtype=dtype)
    x[0, 0], x[1, -1] = 1, -1
    x[2] = torch.cos(2 * np.pi * 3 * torch.arange(length, dtype=dtype) / size)
    x = x.to(device)
    layer = STFT(n_fft=size, win_length=win, hop_length=hop, center=center,
                 pad_mode=pad, verbose=False).to(device).to(dtype)
    values = x.cpu().numpy()
    if center:
        values = np.pad(values, ((0, 0), (size // 2, size // 2)), mode=pad)
    left = (size - win) // 2
    window = np.pad(np.hanning(win + 1)[:-1], (left, size - win - left))
    frames = np.stack([values[:, i:i+size] for i in range(0, values.shape[1]-size+1, hop)], axis=1)
    ref = np.fft.rfft(frames * window).transpose(0, 2, 1)
    c = layer(x, output_format="Complex")
    magnitude = layer(x, output_format="Magnitude")
    phase = layer(x, output_format="Phase")
    for value in (c, magnitude, phase):
        assert value.device == device and value.dtype == dtype
        assert torch.isfinite(value).all()
    # The fixed Fourier kernels are constructed in float32, even on a double layer.
    np.testing.assert_allclose(c.cpu(), np.stack([ref.real, ref.imag], -1), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(magnitude.cpu(), np.abs(ref), atol=1e-5, rtol=1e-5)
    # Phase is undefined for silent bins. Scale it by magnitude before comparing.
    assert torch.allclose(magnitude * phase.cos(), c[..., 0], atol=1e-5)
    assert torch.allclose(magnitude * phase.sin(), c[..., 1], atol=1e-5)


@pytest.mark.parametrize("size", [31, 32])
@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("onesided", [True, False])
def test_inverse_full_or_half_spectrum(device, size, center, onesided):
    hop = 7
    length = size + 8 * hop
    x = torch.randn(2, length).to(device)
    options = dict(n_fft=size, hop_length=hop, window="hamming", center=center, verbose=False)
    transform = STFT(**options, iSTFT=True).to(device)
    inverse = iSTFT(**options).to(device)
    frames = x.cpu().numpy()
    if center:
        frames = np.pad(frames, ((0, 0), (size // 2, size // 2)), mode="reflect")
    frames = np.stack([frames[:, i:i+size] for i in range(0, frames.shape[1]-size+1, hop)], axis=1)
    fft = np.fft.rfft if onesided else np.fft.fft
    ref = fft(frames * np.hamming(size + 1)[:-1]).transpose(0, 2, 1)
    spectrum = torch.tensor(np.stack([ref.real, ref.imag], -1), dtype=x.dtype).to(device)
    original = spectrum.clone()
    for restore in (transform.inverse, inverse):
        actual = restore(spectrum, onesided=onesided, length=length)
        assert actual.shape == x.shape and actual.device == device
        assert torch.allclose(actual, x, atol=2e-5, rtol=1e-5)
        assert torch.equal(spectrum, original)


def test_invalid_stft_inputs(device):
    layer = STFT(n_fft=32, pad_mode="reflect", verbose=False).to(device)
    with pytest.raises(AssertionError, match="shorter"):
        layer(torch.zeros(15).to(device))
    with pytest.raises(ValueError):
        layer(torch.zeros(2, 1, 1, 128).to(device))
    with pytest.raises(NameError, match="iSTFT"):
        layer.inverse(torch.zeros(1, 17, 10, 2).to(device))
    with pytest.raises(AssertionError, match="complex"):
        iSTFT(n_fft=32, verbose=False).to(device)(torch.zeros(1, 17, 10).to(device))
