import librosa
import numpy as np
import pytest
import torch

from nnAudio.features import Gammatonegram, MelSpectrogram, MFCC
from nnAudio.librosa_functions import ParameterError
from parameters import mel_win_parameters

# librosa example audio for testing
example_y, example_sr = librosa.load(librosa.example('vibeace', hq=False))


@pytest.mark.parametrize("n_fft, win_length", mel_win_parameters)
def test_mel_spectrogram(n_fft, win_length, device):
    x = example_y
    melspec = MelSpectrogram(n_fft=n_fft, win_length=win_length, hop_length=512).to(device)
    X = melspec(torch.tensor(x, device=device).unsqueeze(0)).squeeze()
    X_librosa = librosa.feature.melspectrogram(y=x, n_fft=n_fft, win_length=win_length, hop_length=512)
    assert np.allclose(X.cpu(), X_librosa, rtol=1e-3, atol=1e-3)


def test_mel_spectrogram_slaney_norm(device):
    x = example_y
    melspec = MelSpectrogram(norm="slaney", verbose=False).to(device)
    X = melspec(torch.tensor(x, device=device).unsqueeze(0)).squeeze()
    X_librosa = librosa.feature.melspectrogram(y=x, norm="slaney")
    assert np.allclose(X.cpu(), X_librosa, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("cls, options, message", [
    (MelSpectrogram, {"norm": 2}, "Unsupported norm"),
    (MFCC, {"amin": 0}, "amin must be strictly positive"),
])
def test_invalid_parameters(device, cls, options, message):
    with pytest.raises(ParameterError, match=message):
        cls(**options, verbose=False).to(device)


def test_mfcc(device):
    x = example_y
    mfcc = MFCC(sr=example_sr).to(device)
    X = mfcc(torch.tensor(x, device=device).unsqueeze(0)).squeeze()
    X_librosa = librosa.feature.mfcc(y=x, sr=example_sr)
    assert np.allclose(X.cpu(), X_librosa, rtol=1e-3, atol=1e-2)


@pytest.mark.parametrize("cls", [MelSpectrogram, Gammatonegram])
@pytest.mark.parametrize("power", [1.0, 2.0])
def test_filterbank_projection(device, cls, power):
    # No centering or short window. Compute the Fourier transform independently
    # on the CPU to isolate the frequency-axis projection and power convention.
    options = dict(sr=8000, n_fft=128, hop_length=23, center=False, power=power, verbose=False)
    if cls is MelSpectrogram:
        layer = cls(**options, n_mels=12).to(device)
        basis = librosa.filters.mel(sr=8000, n_fft=128, n_mels=12)
    else:
        layer = cls(**options, n_bins=12).to(device)
        basis = layer.gammatone_basis.cpu().numpy()
    x = torch.randn(2, 4097).to(device)
    result = layer(x)
    frames = x.cpu().unfold(-1, 128, 23).numpy()
    spectral = np.abs(np.fft.rfft(frames * np.hanning(129)[:-1], axis=-1)) ** power
    reference = basis @ spectral.transpose(0, 2, 1)
    assert result.device == device and result.dtype == x.dtype
    assert result.shape == reference.shape
    np.testing.assert_allclose(result.cpu(), reference, rtol=1e-4, atol=1e-5)
