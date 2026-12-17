import pytest
import numpy as np
import torch
import librosa
import sys

sys.path.insert(0, "./")
from nnAudio.features import STFT, Griffin_Lim

n_fft = 1024
hop_length = 256
dtypes = [torch.float32, torch.float64, torch.float16, torch.bfloat16]


@pytest.fixture(params=["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"])
def device(request):
    return torch.device(request.param)


@pytest.fixture(scope="module")
def example_y():
    return librosa.load(librosa.example("vibeace", hq=False), duration=3)[0]


def spectral_convergence(y, S):
    """||S - |STFT(y)||| / ||S||, the error measure Griffin-Lim minimises."""
    S_hat = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    assert S_hat.shape == S.shape
    return np.linalg.norm(S - S_hat) / np.linalg.norm(S)


@pytest.mark.parametrize("dtype", dtypes, ids=str)
@pytest.mark.parametrize("batch", [1, 3])
def test_griffin_lim_reconstruction(batch, dtype, example_y, device):
    cuda_bfloat16 = device.type == "cuda" and dtype == torch.bfloat16
    if cuda_bfloat16 and not (
        hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
    ):
        pytest.skip("CUDA bfloat16 support is required for the forward STFT")

    # PyTorch 1.11 and 1.12 lack CUDA bfloat16 reflection padding in STFT.
    pad_mode = "constant" if cuda_bfloat16 else "reflect"
    torch.manual_seed(0)
    x = torch.tensor(example_y, dtype=dtype, device=device).unsqueeze(0).repeat(batch, 1)
    stft = STFT(
        n_fft=n_fft, hop_length=hop_length, pad_mode=pad_mode,
        output_format="Magnitude", verbose=False,
    ).to(device)
    S = stft(x)
    # Griffin_Lim should follow S even when its window starts on the CPU.
    y = Griffin_Lim(n_fft=n_fft, hop_length=hop_length, n_iter=32, pad_mode=pad_mode)(S)

    assert y.shape == (batch, (S.size(-1) - 1) * hop_length)
    assert y.device == S.device == device
    assert y.dtype == S.dtype == dtype
    # Older PyTorch lacks bfloat16 promotion and isfinite. NumPy also needs a cast.
    np_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    assert torch.isfinite(y.to(np_dtype)).all()
    S_np = S[0].to(device="cpu", dtype=np_dtype).numpy()
    # Reference: librosa's fast Griffin-Lim with the same settings.
    y_ref = librosa.griffinlim(S_np, n_iter=32, hop_length=hop_length, n_fft=n_fft, random_state=0)
    sc_ref = spectral_convergence(y_ref, S_np)
    for waveform in y.to(device="cpu", dtype=np_dtype).numpy():
        sc = spectral_convergence(waveform, S_np)
        # Random phase alone gives roughly 1.0; 32 fast-GL iterations land far below.
        assert sc < 0.3
        assert sc < 1.5 * sc_ref


@pytest.mark.parametrize("fft_size", [127, 128])
@pytest.mark.parametrize("n_iter", [0, 2])
@pytest.mark.parametrize("dtype", dtypes, ids=str)
def test_griffin_lim_uncentered(fft_size, n_iter, dtype, device):
    torch.manual_seed(0)
    frames, hop = 61, 32
    S = torch.rand(2, fft_size // 2 + 1, frames, device=device).to(dtype)
    S[1].zero_()
    S.requires_grad_()

    # Hamming has nonzero endpoints, so the unpadded edges are covered.
    layer = Griffin_Lim(
        n_fft=fft_size, hop_length=hop, n_iter=n_iter,
        window="hamming", center=False, device=device,
    )
    y = layer(S)

    assert y.shape == (2, fft_size + (frames - 1) * hop)
    assert y.device == device
    assert y.dtype == dtype
    check_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    y = y.to(check_dtype)
    assert torch.isfinite(y).all()
    assert y[0].abs().max() > 0
    assert y[1].abs().max() == 0
    y.square().mean().backward()
    assert S.grad is not None
    assert S.grad.device == device
    grad = S.grad.to(check_dtype)
    assert torch.isfinite(grad).all()
    assert grad[0].abs().max() > 0
