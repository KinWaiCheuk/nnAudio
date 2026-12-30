import warnings

import pytest
import numpy as np
import torch
import librosa

from nnAudio.features import STFT, Griffin_Lim

n_fft = 1024
hop_length = 256
dtypes = [torch.float32, torch.float64, torch.float16, torch.bfloat16]


@pytest.fixture(scope="module")
def example_y():
    return librosa.load(librosa.example("vibeace", hq=False), duration=3)[0]


def spectral_convergence(y, S, n_fft=n_fft, hop_length=hop_length, win_length=None):
    """||S - |STFT(y)||| / ||S||, the error measure Griffin-Lim minimises."""
    S_hat = np.abs(
        librosa.stft(y, n_fft=n_fft, hop_length=hop_length, win_length=win_length)
    )
    assert S_hat.shape == S.shape
    return np.linalg.norm(S - S_hat) / np.linalg.norm(S)


@pytest.mark.parametrize("dtype", dtypes, ids=str)
@pytest.mark.parametrize("batch", [1, 3])
def test_griffin_lim_reconstruction(batch, dtype, example_y, device):
    cuda_bfloat16 = device.type == "cuda" and dtype == torch.bfloat16
    if cuda_bfloat16:
        with torch.cuda.device(device):
            if not (hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()):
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


@pytest.mark.parametrize(
    "fft_size,win_len,hop,expected_hop",
    [
        (1024, None, None, 256),
        (2048, 400, None, 100),
        (1024, 256, None, 64),
        (1024, 512, None, 128),
        (1024, 512, 256, 256),
    ],
)
def test_griffin_lim_default_hop_length(fft_size, win_len, hop, expected_hop, device):
    stft = STFT(
        n_fft=fft_size, win_length=win_len, hop_length=hop, verbose=False
    ).to(device)
    gl = Griffin_Lim(
        n_fft=fft_size, win_length=win_len, hop_length=hop, device=device
    ).to(device)
    assert gl.hop_length == expected_hop
    assert gl.hop_length == stft.stride
    assert isinstance(gl.hop_length, int)


@pytest.mark.parametrize(
    "fft_size,win_len,expected_hop",
    [
        (2048, 400, 100),  # win_length < n_fft // 4
        (1024, 256, 64),   # win_length == n_fft // 4
        (1024, 512, 128),  # n_fft // 4 < win_length < n_fft
    ],
)
def test_griffin_lim_default_hop_length_reconstruction(
    fft_size, win_len, expected_hop, example_y, device
):
    torch.manual_seed(0)
    x = torch.tensor(example_y, dtype=torch.float32, device=device).unsqueeze(0)
    stft = STFT(
        n_fft=fft_size, win_length=win_len, output_format="Magnitude", verbose=False
    ).to(device)
    S = stft(x)

    gl = Griffin_Lim(n_fft=fft_size, win_length=win_len, n_iter=32, device=device).to(
        device
    )
    y = gl(S)

    assert y.shape == (1, (S.size(-1) - 1) * expected_hop)
    assert y.device == S.device == device
    assert y.dtype == S.dtype == torch.float32
    assert torch.isfinite(y).all()
    S_np = S[0].to(device="cpu", dtype=torch.float32).numpy()
    y_np = y[0].to(device="cpu", dtype=torch.float32).numpy()
    y_ref = librosa.griffinlim(
        S_np, n_iter=32, win_length=win_len, n_fft=fft_size, random_state=0
    )
    sc = spectral_convergence(
        y_np, S_np, n_fft=fft_size, hop_length=expected_hop, win_length=win_len
    )
    sc_ref = spectral_convergence(
        y_ref, S_np, n_fft=fft_size, hop_length=expected_hop, win_length=win_len
    )
    assert sc < 0.3
    assert sc < 1.5 * sc_ref


def _is_autocast_enabled(device_type):
    if hasattr(torch, "is_autocast_enabled"):
        try:
            return torch.is_autocast_enabled(device_type)
        except TypeError:
            if device_type == "cuda":
                return torch.is_autocast_enabled()
    if device_type == "cpu" and hasattr(torch, "is_autocast_cpu_enabled"):
        return torch.is_autocast_cpu_enabled()
    return False


def _get_autocast_dtype(device_type):
    if hasattr(torch, "get_autocast_dtype"):
        try:
            return torch.get_autocast_dtype(device_type)
        except TypeError:
            pass
    if device_type == "cpu" and hasattr(torch, "get_autocast_cpu_dtype"):
        return torch.get_autocast_cpu_dtype()
    if device_type == "cuda" and hasattr(torch, "get_autocast_gpu_dtype"):
        return torch.get_autocast_gpu_dtype()
    return None


def _supported_autocast_dtypes(device):
    device_type = device.type
    if device_type not in ("cpu", "cuda") or not hasattr(torch, "autocast"):
        return []
    supported = []
    for ac_dtype in (torch.float16, torch.bfloat16):
        if device_type == "cuda" and ac_dtype == torch.bfloat16:
            with torch.cuda.device(device):
                if not (
                    hasattr(torch.cuda, "is_bf16_supported")
                    and torch.cuda.is_bf16_supported()
                ):
                    continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with torch.autocast(device_type, dtype=ac_dtype):
                    if (
                        _is_autocast_enabled(device_type)
                        and _get_autocast_dtype(device_type) == ac_dtype
                    ):
                        supported.append(ac_dtype)
        except (RuntimeError, TypeError, ValueError):
            pass
    return supported


@pytest.mark.parametrize("dtype", dtypes, ids=str)
def test_griffin_lim_subclass_forward_runs_once(device, dtype):
    class GainGriffinLim(Griffin_Lim):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0

        def forward(self, S):
            self.calls += 1
            return super().forward(S) * 2.0

    class ScaledGriffinLim(Griffin_Lim):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0

        def forward(self, S, scale):
            self.calls += 1
            return super().forward(S) * scale

    options = dict(n_fft=128, hop_length=32, n_iter=2, device=device)
    plain = Griffin_Lim(**options).to(device)
    gained = GainGriffinLim(**options).to(device)
    scaled = ScaledGriffinLim(**options).to(device)

    torch.manual_seed(0)
    S = torch.rand(2, 65, 16, device=device).to(dtype)
    check_dtype = torch.float64 if dtype == torch.float64 else torch.float32

    with torch.no_grad():
        torch.manual_seed(42)
        expected_gain = plain(S) * 2.0
        torch.manual_seed(42)
        actual_gain = gained(S)
    assert gained.calls == 1
    assert actual_gain.device == device and actual_gain.dtype == dtype
    assert actual_gain.shape == expected_gain.shape
    assert torch.equal(actual_gain.to(check_dtype), expected_gain.to(check_dtype))

    with torch.no_grad():
        torch.manual_seed(42)
        expected_scaled = plain(S) * 0.5
        torch.manual_seed(42)
        actual_scaled = scaled(S, 0.5)
    assert scaled.calls == 1
    assert actual_scaled.device == device and actual_scaled.dtype == dtype
    assert actual_scaled.shape == expected_scaled.shape
    assert torch.equal(actual_scaled.to(check_dtype), expected_scaled.to(check_dtype))


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16], ids=["float16", "bfloat16"]
)
def test_griffin_lim_half_precision_autocast_and_parity(device, dtype, monkeypatch):
    layer = Griffin_Lim(n_fft=128, hop_length=32, n_iter=4, device=device).to(device)
    torch.manual_seed(0)
    S = (torch.rand(2, 65, 20, device=device) * 10.0).to(dtype)
    S.requires_grad_()

    with torch.no_grad():
        torch.manual_seed(123)
        expected = layer(S.detach().float()).to(dtype)

    torch.manual_seed(123)
    out = layer(S)
    assert out.device == device
    assert out.dtype == dtype and out.shape == expected.shape
    assert torch.isfinite(out.float()).all()
    assert torch.equal(out.float(), expected.float())

    out.float().square().mean().backward()
    assert S.grad is not None
    assert S.grad.device == device and S.grad.dtype == dtype
    assert torch.isfinite(S.grad.float()).all()
    assert S.grad.float().abs().max() > 0

    real_istft = torch.istft
    for ac_dtype in _supported_autocast_dtypes(device):
        istft_autocast_states = []

        def tracked_istft(*args, **kwargs):
            istft_autocast_states.append(_is_autocast_enabled(device.type))
            return real_istft(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(torch, "istft", tracked_istft)
            with torch.autocast(device.type, dtype=ac_dtype):
                with torch.no_grad():
                    torch.manual_seed(123)
                    ac_out = layer(S.detach())
                assert _is_autocast_enabled(device.type)
                assert _get_autocast_dtype(device.type) == ac_dtype
        assert not _is_autocast_enabled(device.type)
        assert istft_autocast_states
        assert not any(istft_autocast_states)
        assert ac_out.device == device
        assert ac_out.dtype == dtype and ac_out.shape == expected.shape
        assert torch.isfinite(ac_out.float()).all()
        assert torch.equal(ac_out.float(), expected.float())


def test_griffin_lim_state_dict_and_float_dtypes(device):
    layer = Griffin_Lim(n_fft=128, hop_length=32, n_iter=2, device=device).to(device)
    state = layer.state_dict()
    assert state == {}

    restored = Griffin_Lim(n_fft=128, hop_length=32, n_iter=2, device=device).to(device)
    restored.load_state_dict(state)

    for dtype in (torch.float32, torch.float64):
        torch.manual_seed(0)
        S = torch.rand(2, 65, 16, device=device, dtype=dtype, requires_grad=True)
        with torch.no_grad():
            torch.manual_seed(7)
            ref = layer(S.detach())
        torch.manual_seed(7)
        out = restored(S)
        assert out.device == device and out.dtype == dtype
        assert torch.isfinite(out).all()
        assert torch.equal(out, ref)

        out.square().mean().backward()
        assert S.grad is not None
        assert S.grad.device == device and S.grad.dtype == dtype
        assert torch.isfinite(S.grad).all()
        assert S.grad.abs().max() > 0
