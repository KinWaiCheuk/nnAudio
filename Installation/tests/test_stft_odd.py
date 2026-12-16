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
    assert torch.allclose(restored.to(x.dtype), x, atol=1e-5)
