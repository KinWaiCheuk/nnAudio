import librosa
import numpy as np
import pytest
import torch

from nnAudio.features import CQT2010, CQT2010v2, VQT

y, sr = librosa.load(librosa.ex("choice"), duration=5)


def test_vqt_trainable_octave_kernels(device):
    layer = VQT(sr=4096, fmin=192, n_bins=18, bins_per_octave=6, hop_length=15,
                earlydownsample=False, trainable=True, verbose=False).to(device)
    x = torch.randn(1, 513).to(device).requires_grad_()
    layer(x).square().mean().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().max() > 0

    # A differentiable waveform alone does not make the filters trainable.
    params = dict(layer.named_parameters())
    for octave in range(3):
        for part in ("real", "imag"):
            name = f"cqt_kernels_{part}_{octave}"
            assert name in params, f"VQT(trainable=True) must register {name} as a parameter"
            kernel = params[name]
            assert kernel.requires_grad and kernel.grad is not None
            assert kernel.grad.device == device
            assert torch.isfinite(kernel.grad).all() and kernel.grad.abs().max() > 0
    before = {name: p.detach().clone() for name, p in params.items()}
    torch.optim.SGD(layer.parameters(), lr=1e-3).step()
    for name, p in params.items():
        assert not torch.equal(before[name], p)


@pytest.mark.parametrize("output_format", ["Magnitude", "Complex", "Phase"])
def test_vqt_gamma_zero(device, output_format):
    x = torch.tensor(y).unsqueeze(0).to(device)
    options = dict(sr=sr, verbose=False, output_format=output_format)
    expected = CQT2010v2(**options).to(device)(x)
    actual = VQT(**options, gamma=0).to(device)(x)
    assert actual.device == device and torch.equal(actual, expected)


@pytest.mark.parametrize("hop, pad_mode", [(65, "constant"), (66, "reflect")])
def test_vqt_octave_hop_alignment(hop, pad_mode, device):
    # Compare the same impulse relative to an interior frame. Hop 64 divides
    # evenly at all four octaves, whose kernel widths vary with gamma.
    def impulse_frame(stride):
        x = torch.zeros(8193, device=device)
        x[63 * stride] = 1
        layer = VQT(sr=8000, fmin=125, n_bins=48, hop_length=stride, gamma=24,
                    pad_mode=pad_mode, output_format="Complex", verbose=False).to(device)
        return layer(x)[:, :, 63]

    assert torch.allclose(impulse_frame(hop), impulse_frame(64), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("hop, length", [(3, 128), (441, 22050)])
def test_vqt_gamma_zero_uneven_hop(hop, length, device):
    options = dict(hop_length=hop, n_bins=36, pad_mode="constant",
                   output_format="Complex", verbose=False)
    x = torch.randn(length, generator=torch.Generator().manual_seed(141)).to(device)
    actual = VQT(gamma=0, **options).to(device)(x)
    assert actual.shape == (1, 36, 1 + length // hop, 2)
    assert torch.allclose(actual, CQT2010v2(**options).to(device)(x))


def test_odd_hop_releases_windows_before_next_octave(monkeypatch, device):
    import weakref
    from nnAudio.features.cqt import _odd_hop_octaves

    windows = []
    linear = torch.nn.functional.linear

    def track_windows(x, weight):
        windows.append(weakref.ref(x))
        return linear(x, weight)

    monkeypatch.setattr(torch.nn.functional, "linear", track_windows)
    x = torch.arange(9, dtype=torch.float32, device=device).view(1, 1, -1)
    lowpass = torch.tensor([[[1., 0.]]], device=device)
    kernel = torch.tensor([[[0., 1.]]], device=device)
    padding = torch.nn.ConstantPad1d(1, 0)
    octaves = _odd_hop_octaves(x, 3, lowpass, [(kernel, kernel, padding)] * 2)
    first = next(octaves)
    assert first.device == device
    assert first[0, 0, :, 0].tolist() == [0., 3., 6., 0.]
    assert windows and all(ref() is None for ref in windows)


@pytest.mark.parametrize("hop", [96, 441])
def test_vqt_legacy_early_downsampling(hop, device):
    # Both hops used to select the same factor (16) and buffers as hop 512.
    options = dict(n_bins=36, pad_mode="constant", verbose=False)
    legacy = VQT(hop_length=512, **options).state_dict()
    legacy._metadata[""]["version"] = 1
    layer = VQT(hop_length=hop, **options).to(device)
    x = torch.randn(4096, generator=torch.Generator().manual_seed(141)).to(device)
    expected = layer(x)
    layer.load_state_dict(legacy)
    assert torch.allclose(layer(x), expected)


@pytest.mark.parametrize("gamma", [0, 1, 2, 5, 10])
def test_vqt(device, gamma):
    expected = np.abs(librosa.vqt(y, sr=sr, gamma=gamma))
    layer = VQT(sr=sr, gamma=gamma, verbose=False).to(device)
    actual = layer(torch.tensor(y).unsqueeze(0).to(device))[0]
    assert actual.device == device and actual.shape == expected.shape
    # Keep the historical peak-error bound and also check the whole spectrogram.
    np.testing.assert_allclose(actual.cpu(), expected, rtol=1e-3, atol=0.8)
    assert np.linalg.norm(actual.cpu().numpy() - expected) < 0.2 * np.linalg.norm(expected)


@pytest.mark.parametrize("cls", [CQT2010, CQT2010v2, VQT])
@pytest.mark.parametrize("length,hop", [(129, 3), (512, 32), (513, 65), (2049, 66)])
def test_octave_batch_boundary_gradients(device, cls, length, hop):
    # Partial bottom octave and non-divisible hops exercise the phase gather.
    layer = cls(sr=8000, fmin=125, n_bins=37, hop_length=hop, earlydownsample=False,
                pad_mode="constant", output_format="Complex", verbose=False).to(device)
    x = torch.randn(2, length * 2).to(device)[:, ::2].requires_grad_()
    spec = layer(x)
    assert spec.shape == (2, 37, 1 + length // hop, 2)
    assert spec.device == device
    # The rows must remain independent through the multi-phase reshape and scatter.
    spec[0].square().sum().backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[0].abs().max() > 0
    assert x.grad[1].abs().max() == 0
    for i in range(2):
        assert torch.allclose(spec[i], layer(x[i].detach().contiguous())[0], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("cls", [CQT2010, CQT2010v2, VQT])
def test_short_reflect_fallback(device, cls):
    options = dict(sr=8000, fmin=125, n_bins=24, hop_length=15,
                   earlydownsample=False, output_format="Complex", verbose=False)
    x = torch.randn(2, 37).to(device)
    with pytest.warns(UserWarning, match="reflection"):
        actual = cls(pad_mode="reflect", **options).to(device)(x)
    expected = cls(pad_mode="constant", **options).to(device)(x)
    assert actual.device == device and actual.shape == (2, 24, 3, 2)
    assert torch.allclose(actual, expected)
