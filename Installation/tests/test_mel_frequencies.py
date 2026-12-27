import librosa
import numpy as np
import pytest
import torch

from nnAudio.features import MelSpectrogram
from nnAudio.librosa_functions import fft_frequencies, get_mel


@pytest.mark.parametrize("n_fft", [8, 9, 511, 512])
def test_real_fft_bin_centers(device, n_fft):
    expected = np.arange(n_fft // 2 + 1) * (1800.0 / n_fft)
    np.testing.assert_allclose(fft_frequencies(1800, n_fft), expected)


def test_odd_final_bin_contributes_to_last_filter(device):
    # Below 1 kHz the default mel scale is linear. The last triangle
    # peaks at 600 Hz and falls to zero at 900 Hz. Bin 4 is at 800 Hz.
    weights = get_mel(sr=1800, n_fft=9, n_mels=2, norm=None)
    np.testing.assert_allclose(weights[:, -1], [0.0, 1.0 / 3.0])


def test_odd_fft_mel_spectrogram(device):
    samples = np.random.default_rng(0).standard_normal(2048).astype(np.float32)
    params = dict(sr=16000, n_fft=511, hop_length=128, n_mels=32, pad_mode="constant")
    expected = librosa.feature.melspectrogram(y=samples, **params)
    layer = MelSpectrogram(**params).to(device)
    actual = layer(torch.from_numpy(samples).unsqueeze(0).to(device))
    np.testing.assert_allclose(actual[0].cpu().numpy(), expected, rtol=1e-3, atol=1e-3)
