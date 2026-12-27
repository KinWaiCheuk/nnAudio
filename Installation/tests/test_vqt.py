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


@pytest.mark.parametrize("normalization_type", ["librosa", "wrap"])
@pytest.mark.parametrize("rate, n_bins", [(44100, 84), (22050, 48)])
def test_vqt_early_downsampling(device, rate, n_bins, normalization_type):
    # 440 Hz is 45 semitones above the default fmin of 32.7 Hz.
    x = torch.sin(2 * np.pi * 440 / rate * torch.arange(2 * rate)).to(device)
    options = dict(sr=rate, n_bins=n_bins, verbose=False)
    layer = VQT(**options).to(device)
    assert layer.downsample_factor > 1
    actual = layer(x, normalization_type=normalization_type)[0]
    reference = VQT(earlydownsample=False, **options).to(device)
    expected = reference(x, normalization_type=normalization_type)[0]
    frame = actual.shape[-1] // 2
    assert actual[:, frame].argmax() == 45
    assert torch.allclose(actual[45, frame], expected[45, frame], rtol=1e-2)


def input_rate_kernels(**options):
    """Return the kernels that older versions used even with early downsampling."""
    state = VQT(earlydownsample=False, **options).state_dict()
    return {name: value for name, value in state.items() if name.startswith("cqt_kernels")}


@pytest.mark.parametrize("trainable", [False, True])
def test_vqt_load_input_rate_kernels(device, trainable):
    options = dict(sr=44100, trainable=trainable, verbose=False)
    layer = VQT(**options).to(device)
    expected = {name: value.clone() for name, value in layer.state_dict().items()}
    old = VQT(**options).state_dict()
    old.update(input_rate_kernels(**options))
    # The result must not depend on the checkpoint that was loaded before.
    layer.load_state_dict({name: torch.zeros_like(value) for name, value in expected.items()})
    with pytest.warns(UserWarning, match="early downsampling"):
        layer.load_state_dict(old)
    for name, value in layer.state_dict().items():
        assert value.device == device and torch.equal(value, expected[name]), name


@pytest.mark.parametrize("sr, hop", [(44100, 512), (22050, 441)])
def test_vqt_load_plain_dict_keeps_kernels(device, sr, hop):
    # A plain dict has no version. Only kernels for the input rate may be replaced.
    layer = VQT(sr=sr, hop_length=hop, n_bins=36, trainable=True, verbose=False).to(device)
    state = {name: value / 2 if name.startswith("cqt_kernels") else value
             for name, value in layer.state_dict().items()}
    layer.load_state_dict(state)
    for name, parameter in layer.named_parameters():
        assert torch.equal(parameter, state[name]), name


@pytest.mark.parametrize("hop", [96, 441])
def test_vqt_legacy_early_downsampling(hop, device):
    # Both hops used to select the same factor (16) and buffers as hop 512.
    options = dict(n_bins=36, pad_mode="constant", verbose=False)
    legacy = VQT(hop_length=512, **options).state_dict()
    legacy.update(input_rate_kernels(hop_length=512, **options))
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
