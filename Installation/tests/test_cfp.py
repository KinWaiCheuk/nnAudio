import os

import librosa
import numpy as np
import pytest
import torch

from nnAudio.features import CFP, Combined_Frequency_Periodicity

dir_path = os.path.dirname(os.path.realpath(__file__))
# librosa example audio for testing
example_y, example_sr = librosa.load(librosa.example('vibeace', hq=False))


def test_cfp_original(device):
    x = torch.tensor(example_y, device=device).unsqueeze(0)

    cfp_layer = Combined_Frequency_Periodicity(
        fr=2,
        fs=44100,
        hop_length=320,
        window_size=2049,
        fc=80,
        tc=0.001,
        g=[0.24, 0.6, 1],
        NumPerOct=48,
    ).to(device)
    X = cfp_layer(x)
    ground_truth = torch.load(
        os.path.join(
            dir_path,
            "ground-truths/cfp_original.pt"),
        map_location=device
    )

    assert len(X) == len(ground_truth) == 4
    for actual, ref in zip(X, ground_truth):
        assert actual.shape == ref.shape and actual.device == device
        assert torch.allclose(actual.log1p(), ref.log1p(), rtol=1e-3, atol=0.9)
        assert (actual - ref).norm() < 0.3 * ref.norm()


def test_cfp_new(device):
    x = torch.tensor(example_y, device=device).unsqueeze(0)

    cfp_layer = CFP(
        fr=2,
        fs=44100,
        hop_length=320,
        window_size=2049,
        fc=80,
        tc=0.001,
        g=[0.24, 0.6, 1],
        NumPerOct=48,
    ).to(device)
    X = cfp_layer(x)
    ground_truth = torch.load(
        os.path.join(dir_path, "ground-truths/cfp_new.pt"),
        map_location=device
    )
    assert X.shape == ground_truth.shape and X.device == device
    # The historical reference differs by ~29% in L2. The old absolute log
    # tolerance of 2.5 even accepted an all-zero result.
    assert (X - ground_truth).norm() < 0.3 * ground_truth.norm()


# Other layers accept (len), (batch, len) and (batch, 1, len); CFP should too
@pytest.mark.parametrize("layer_class", [Combined_Frequency_Periodicity, CFP])
def test_cfp_input_shapes(layer_class, device):
    x = torch.tensor(example_y[: 2 * example_sr], device=device)
    layer = layer_class(fs=example_sr).to(device)

    expected = layer(x.unsqueeze(0))
    if isinstance(expected, torch.Tensor):
        expected = (expected,)

    for inp in (x, x.unsqueeze(0).unsqueeze(0)):
        out = layer(inp)
        if isinstance(out, torch.Tensor):
            out = (out,)
        for o, e in zip(out, expected):
            assert o.shape == e.shape
            assert torch.equal(o, e)

    with pytest.raises(ValueError):
        layer(x.reshape(1, 2, -1))


@pytest.mark.parametrize("cls", [Combined_Frequency_Periodicity, CFP])
@pytest.mark.parametrize("g", [[0.24, 0.6, 1], [0.24, 0.6], [0.24, 0, 1]])
def test_cfp_backward(device, cls, g):
    layer = cls(fs=8000, fr=20, hop_length=32, window_size=257, g=g, NumPerOct=12).to(device)
    x = torch.randn(2, 2049).to(device).requires_grad_()
    y = layer(x)
    if isinstance(y, tuple):
        y = y[0]
    assert y.device == device and torch.isfinite(y).all()
    y.square().mean().backward()
    assert x.grad.device == device
    assert torch.isfinite(x.grad).all() and x.grad.abs().max() > 0


def test_cfp_gradient_matches_finite_difference(device):
    # smooth exponents: the default ones are too steep near zero for finite differences
    layer = CFP(fs=16000, g=[1, 2, 1]).to(device).double()
    x = torch.randn(1, 8000, dtype=torch.float64).to(device).requires_grad_()
    direction = torch.randn_like(x)
    layer(x).sum().backward()
    analytic = (x.grad * direction).sum()
    eps = 1e-6
    with torch.no_grad():
        numeric = (
            layer(x + eps * direction).sum() - layer(x - eps * direction).sum()
        ) / (2 * eps)
    assert torch.allclose(analytic, numeric, rtol=1e-3)


def test_cfp_interior_frames(device):
    # The original interface discards the first and last STFT frame.
    options = dict(fs=8000, fr=20, hop_length=32, window_size=257, NumPerOct=12)
    x = torch.randn(2, 2049).to(device)
    short, spectrum, periodicity, quefrency = Combined_Frequency_Periodicity(**options).to(device)(x)
    full = CFP(**options).to(device)(x)
    assert short.shape == spectrum.shape == periodicity.shape == quefrency.shape
    assert torch.allclose(short, periodicity * quefrency)
    assert torch.allclose(short, full[..., 1:-1], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("cls", [CFP, Combined_Frequency_Periodicity])
def test_cfp_numpy_reference(device, cls):
    # Rebuild the nonlinear Fourier stages with NumPy at a small sample rate.
    layer = cls(fs=8000, fr=20, hop_length=32, window_size=257, NumPerOct=12).to(device).double()
    x = torch.randn(2, 1025, dtype=torch.float64).to(device)
    actual = layer(x)
    size = layer.N
    padded = np.pad(x.cpu().numpy(), ((0, 0), (size // 2, size // 2)))
    frames = np.stack([padded[:, i:i+size] for i in range(0, x.size(-1), 32)], axis=1)
    if cls is Combined_Frequency_Periodicity:
        frames = frames[:, 1:-1]
    padding = size - layer.window_size
    window = np.pad(layer.h.cpu().numpy(), (padding // 2, padding - padding // 2))
    raw = np.abs(np.fft.fft(frames * window)) / np.linalg.norm(window)
    spec = raw ** 0.24

    def transform(a, cutoff, power):
        result = np.fft.fft(a).real / np.sqrt(size)
        result[..., :cutoff] = result[..., -cutoff:] = 0
        return np.maximum(result, 0) ** power

    quef = transform(spec, 8, 0.6)
    spec = transform(quef, 4, 1)
    freq = layer.freq2logfreq_matrix.cpu().numpy()
    quef_map = layer.quef2logfreq_matrix.cpu().numpy()
    f0 = freq @ raw[..., :freq.shape[1]].transpose(0, 2, 1)
    f1 = freq @ spec[..., :freq.shape[1]].transpose(0, 2, 1)
    q = quef_map @ quef[..., :quef_map.shape[1]].transpose(0, 2, 1)
    refs = (f1 * q, f0, f1, q)
    values = actual if cls is Combined_Frequency_Periodicity else (actual,)
    for value, ref in zip(values, refs):
        assert value.device == device and value.dtype == x.dtype
        np.testing.assert_allclose(value.cpu(), ref, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("cls", [Combined_Frequency_Periodicity, CFP])
@pytest.mark.parametrize("g", [[0, 0.6, 1], [0, 0, 1]])
def test_cfp_log_compression_first_layer(device, cls, g):
    layer = cls(
        fs=8000, fr=20, hop_length=32, window_size=257, g=g, NumPerOct=12
    ).to(device)
    torch.manual_seed(0)
    x = torch.randn(2, 2049).to(device).requires_grad_()
    out = layer(x)
    y = out[0] if isinstance(out, tuple) else out

    assert y.device == device and torch.isfinite(y).all()
    assert y.abs().max() > 0

    y.square().mean().backward()
    assert x.grad.device == device
    assert torch.isfinite(x.grad).all() and x.grad.abs().max() > 0


@pytest.mark.parametrize("cls", [Combined_Frequency_Periodicity, CFP])
def test_cfp_log_compression_matches_numpy(device, cls):
    layer = cls(
        fs=8000, fr=20, hop_length=32, window_size=257, g=[0, 0.6, 1], NumPerOct=12
    ).to(device).double()
    torch.manual_seed(0)
    x = torch.randn(2, 1025, dtype=torch.float64).to(device)
    actual = layer(x)

    size = layer.N
    padded = np.pad(x.cpu().numpy(), ((0, 0), (size // 2, size // 2)))
    frames = np.stack([padded[:, i : i + size] for i in range(0, x.size(-1), 32)], axis=1)
    if cls is Combined_Frequency_Periodicity:
        frames = frames[:, 1:-1]
    padding = size - layer.window_size
    window = np.pad(layer.h.cpu().numpy(), (padding // 2, padding - padding // 2))
    raw = np.abs(np.fft.fft(frames * window)) / np.linalg.norm(window)
    spec = np.log(np.maximum(raw, 0) + 1e-8)

    def transform(a, cutoff, power):
        result = np.fft.fft(a).real / np.sqrt(size)
        result[..., :cutoff] = result[..., -cutoff:] = 0
        return np.maximum(result, 0) ** power

    quef = transform(spec, 8, 0.6)
    spec = transform(quef, 4, 1)
    freq = layer.freq2logfreq_matrix.cpu().numpy()
    quef_map = layer.quef2logfreq_matrix.cpu().numpy()
    f0 = freq @ raw[..., : freq.shape[1]].transpose(0, 2, 1)
    f1 = freq @ spec[..., : freq.shape[1]].transpose(0, 2, 1)
    q = quef_map @ quef[..., : quef_map.shape[1]].transpose(0, 2, 1)
    refs = (f1 * q, f0, f1, q)
    values = actual if cls is Combined_Frequency_Periodicity else (actual,)
    for value, ref in zip(values, refs):
        assert value.device == device and value.dtype == x.dtype
        np.testing.assert_allclose(value.cpu(), ref, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("cls", [Combined_Frequency_Periodicity, CFP])
@pytest.mark.parametrize("cutoff", [0, 4])
def test_cfp_nonlinear_func_log_cutoff(device, cls, cutoff):
    layer = cls(
        fs=8000, fr=20, hop_length=32, window_size=257, NumPerOct=12
    ).to(device)
    torch.manual_seed(0)
    x = torch.randn(2, 5, 32).to(device).requires_grad_()
    y = layer.nonlinear_func(x, 0, cutoff)

    expected = torch.log(torch.relu(x.detach()) + 1e-8)
    if cutoff > 0:
        expected[:, :, :cutoff] = 0
        expected[:, :, -cutoff:] = 0

    assert y.device == device
    assert torch.allclose(y, expected)
    y.square().mean().backward()
    assert x.grad.device == device
    assert torch.isfinite(x.grad).all() and x.grad.abs().max() > 0


@pytest.mark.parametrize("cls", [Combined_Frequency_Periodicity, CFP])
@pytest.mark.parametrize(
    "fs,fr,fc",
    [
        (8000, 20, 40),
        (8000, 20, 30),
        (16000, 50, 80),
        (8000, 20, 5),
    ],
)
def test_cfp_low_fc_quefrency_bounds(device, cls, fs, fr, fc):
    layer = cls(
        fs=fs, fr=fr, hop_length=32, window_size=257, fc=fc, NumPerOct=12
    ).to(device)
    half_n = int(round(layer.N / 2))
    assert layer.HighQuefIdx == half_n
    assert layer.quef2logfreq_matrix.shape[1] == half_n

    torch.manual_seed(0)
    x = torch.randn(2, 2049).to(device).requires_grad_()
    out = layer(x)
    y = out[0] if isinstance(out, tuple) else out

    assert y.device == device and torch.isfinite(y).all()
    assert y.abs().max() > 0

    y.square().mean().backward()
    assert x.grad.device == device
    assert torch.isfinite(x.grad).all() and x.grad.abs().max() > 0

    if (fs, fr, fc) == (8000, 20, 30):
        # One octave up (fc=60) shares the exact same log-frequency grid from bin 12 onward.
        ref = cls(
            fs=fs, fr=fr, hop_length=32, window_size=257, fc=60, NumPerOct=12
        ).to(device)
        assert torch.equal(
            layer.quef2logfreq_matrix[13:, : ref.HighQuefIdx],
            ref.quef2logfreq_matrix[1:],
        )
        assert layer.quef2logfreq_matrix[13:, ref.HighQuefIdx :].abs().max() == 0
        # Bands whose upper edge lies below fs / (half_n - 1) have no resolvable quefrency bin.
        assert layer.quef2logfreq_matrix[1:4].abs().max() == 0


@pytest.mark.parametrize("cls", [Combined_Frequency_Periodicity, CFP])
def test_cfp_low_fc_zero_cutoff_log_compression(device, cls):
    layer = cls(
        fs=8000,
        fr=20,
        hop_length=32,
        window_size=257,
        fc=8,
        g=[0.24, 0.6, 0],
        NumPerOct=12,
    ).to(device)
    assert layer.fc_idx == 0

    torch.manual_seed(0)
    x = torch.randn(2, 2049).to(device).requires_grad_()
    out = layer(x)
    y = out[0] if isinstance(out, tuple) else out

    assert y.device == device and torch.isfinite(y).all()
    assert y.abs().max() > 0

    y.square().mean().backward()
    assert x.grad.device == device
    assert torch.isfinite(x.grad).all() and x.grad.abs().max() > 0


@pytest.mark.parametrize("cls", [Combined_Frequency_Periodicity, CFP])
def test_cfp_default_state_dict_compatibility(device, cls):
    layer = cls().to(device)
    state = layer.state_dict()
    assert layer.HighQuefIdx == 201
    assert set(state.keys()) == {"h", "freq2logfreq_matrix", "quef2logfreq_matrix"}
    assert state["h"].shape == (2049,)
    assert state["freq2logfreq_matrix"].shape == (174, 501)
    assert state["quef2logfreq_matrix"].shape == (174, 201)

    reloaded = cls().to(device)
    reloaded.load_state_dict(state, strict=True)

    torch.manual_seed(0)
    x = torch.randn(1, 8000).to(device)
    expected = layer(x)
    actual = reloaded(x)
    expected = expected if isinstance(expected, tuple) else (expected,)
    actual = actual if isinstance(actual, tuple) else (actual,)
    for a, e in zip(actual, expected):
        assert a.device == device and torch.equal(a, e)


