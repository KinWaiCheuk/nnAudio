import numpy as np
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

