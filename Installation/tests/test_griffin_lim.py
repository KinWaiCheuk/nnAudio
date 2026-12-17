import pytest
import numpy as np
import torch
import librosa
import sys

sys.path.insert(0, "./")
from nnAudio.features import STFT, Griffin_Lim

n_fft = 1024
hop_length = 256

example_y, example_sr = librosa.load(librosa.example("vibeace", hq=False), duration=3)


def spectral_convergence(y, S):
    """||S - |STFT(y)||| / ||S||, the error measure Griffin-Lim minimises."""
    S_hat = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    frames = min(S.shape[-1], S_hat.shape[-1])
    return np.linalg.norm(S[:, :frames] - S_hat[:, :frames]) / np.linalg.norm(S)


# STFT keeps the waveform's dtype, so Griffin_Lim must handle half precision and float64 as well as float32
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("batch", [1, 3])
def test_griffin_lim_reconstruction(batch, dtype):
    torch.manual_seed(0)
    x = torch.tensor(example_y, dtype=dtype).unsqueeze(0).repeat(batch, 1)
    S = STFT(n_fft=n_fft, hop_length=hop_length, output_format="Magnitude", verbose=False)(x)
    y = Griffin_Lim(n_fft=n_fft, hop_length=hop_length, n_iter=32)(S)

    assert y.shape[0] == batch
    assert y.dtype == dtype
    assert torch.isfinite(y).all()

    np_dtype = torch.promote_types(dtype, torch.float32)  # numpy has no bfloat16
    S_np = S[0].to(np_dtype).numpy()
    # Reference: librosa's fast Griffin-Lim with the same settings.
    y_ref = librosa.griffinlim(S_np, n_iter=32, hop_length=hop_length, n_fft=n_fft, random_state=0)
    sc_ref = spectral_convergence(y_ref, S_np)
    for b in range(batch):
        sc = spectral_convergence(y[b].to(np_dtype).numpy(), S_np)
        # Random phase alone gives roughly 1.0; 32 fast-GL iterations land far below.
        assert sc < 0.3
        assert sc < 1.5 * sc_ref
