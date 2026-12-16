"""Round-trip the highest positive bin, which has a partner for odd FFT sizes."""

import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, "./")
from nnAudio.features import STFT, iSTFT


@pytest.mark.parametrize("n_fft", [31, 32, 63, 64])
@pytest.mark.parametrize("standalone", [False, True])
def test_inverse_highest_bin(n_fft, standalone):
    t = torch.arange(4 * n_fft, dtype=torch.float32)
    x = torch.cos(2 * np.pi * (n_fft // 2) * t / n_fft).unsqueeze(0)
    options = dict(n_fft=n_fft, hop_length=n_fft // 4, verbose=False)
    transform = STFT(**options, iSTFT=not standalone)
    spectrum = transform(x, output_format="Complex")
    inverse = iSTFT(**options) if standalone else transform.inverse
    restored = inverse(spectrum, onesided=True, length=x.shape[-1])
    assert torch.allclose(restored, x, atol=1e-5)


@pytest.mark.parametrize("strict", [True, False])
def test_load_checkpoint_from_before_odd_fix(strict):
    stft = STFT(n_fft=31, hop_length=7, iSTFT=True, verbose=False)
    state = stft.state_dict()
    # Older inverse kernels omitted the mirror of the highest positive bin.
    mirror = stft.n_fft // 2 + 1
    for name in ("kernel_sin_inv", "kernel_cos_inv"):
        kernel = state[name]
        state[name] = torch.cat((kernel[:mirror], kernel[mirror + 1 :]))
    stft.load_state_dict(state, strict=strict)

    x = torch.randn(1, 8 * 31)
    spectrum = stft(x, output_format="Complex")
    restored = stft.inverse(spectrum, onesided=True, length=x.shape[-1])
    assert torch.allclose(restored, x, atol=1e-5)
