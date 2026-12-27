import os

import numpy as np
import pytest
import torch
from scipy.signal import chirp

from nnAudio.features import CQT1992, CQT1992v2, CQT2010, CQT2010v2, VQT

dir_path = os.path.dirname(os.path.realpath(__file__))


@pytest.mark.parametrize("cls", [CQT2010, CQT2010v2])
def test_cqt2010_uneven_hop_gradients(device, cls):
    # Three octaves must share the original frame grid even when the hop
    # is not divisible by either downsampling factor.
    options = dict(sr=4096, fmin=192, n_bins=18, bins_per_octave=6,
                   earlydownsample=False, output_format="Complex", verbose=False)
    x = torch.randn(1, 513).to(device).requires_grad_()
    spectrum = cls(hop_length=15, **options).to(device)(x)
    assert spectrum.shape == (1, 18, 1 + x.size(-1) // 15, 2)
    assert spectrum.device == device and torch.isfinite(spectrum).all()

    # Cropping each octave to 35 frames can still leave bins misaligned.
    # Hops 15 and 4 sample the same centers every 60 samples.
    ref = x.detach().clone().requires_grad_()
    aligned = cls(hop_length=4, **options).to(device)(ref)[:, :, ::15]
    common = spectrum[:, :, ::4]
    assert torch.allclose(common, aligned, rtol=1e-4, atol=1e-5)
    probe = torch.randn_like(common)
    common.backward(probe)
    aligned.backward(probe)
    assert torch.isfinite(x.grad).all() and x.grad.abs().max() > 0
    assert torch.allclose(x.grad, ref.grad, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("cls", [CQT2010, CQT2010v2])
@pytest.mark.parametrize("hop,reference", [(17, 4), (40, 8)])
def test_cqt2010_uneven_hop_early_downsampling(device, cls, hop, reference):
    # CQT2010 used to downsample both by 4, which shortened hop 17 to 16. Each
    # reference hop has the right factor (1 and 2) and halves exactly every octave.
    options = dict(sr=8000, fmin=50, n_bins=18, bins_per_octave=6,
                   output_format="Complex", verbose=False)
    x = torch.randn(1, 2049).to(device)
    actual = cls(hop_length=hop, **options).to(device)(x)
    assert actual.shape == (1, 18, 1 + x.size(-1) // hop, 2)
    aligned = cls(hop_length=reference, **options).to(device)(x)
    common = int(np.lcm(hop, reference))
    assert torch.allclose(actual[:, :, ::common // hop], aligned[:, :, ::common // reference],
                          rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("cls,fmin", [(CQT1992, 220), (CQT2010, 110)])
def test_cqt_log_sweep(device, cls, fmin):
    sr, hop, bins = 44100, 512, 160
    t = np.arange(sr) / sr
    x = torch.tensor(chirp(t, f0=55, f1=sr / 2, t1=1, method="logarithmic"),
                     dtype=torch.float32).to(device)
    layer = cls(sr=sr, hop_length=hop, fmin=fmin, n_bins=bins, bins_per_octave=24).to(device)
    mag = layer(x, output_format="Magnitude")
    comp = layer(x, output_format="Complex")
    phase = layer(x, output_format="Phase")
    assert mag.shape == (1, bins, 1 + sr // hop)
    assert comp.shape == phase.shape == mag.shape + (2,)
    for output in (mag, comp, phase):
        assert output.device == device and torch.isfinite(output).all()
    assert torch.allclose(mag, comp.norm(dim=-1), atol=1e-5)
    assert torch.allclose(phase.norm(dim=-1), torch.ones_like(mag), atol=1e-6)

    # Away from the padded ends, the peak follows the chirp's instantaneous frequency.
    for frame in (35, 45, 55, 65):
        frequency = 55 * (sr / 110) ** (frame * hop / sr)
        expected_bin = 24 * np.log2(frequency / fmin)
        assert abs(mag[0, :, frame].argmax().item() - expected_bin) <= 1


@pytest.mark.parametrize("cls", [CQT1992, CQT1992v2, CQT2010, CQT2010v2, VQT])
@pytest.mark.parametrize("output_format", ["Complex", "Phase"])
def test_cqt_tone_phase(device, cls, output_format):
    # Bin 12 is 500 Hz. Every frame is exactly two periods apart, so both
    # real and imaginary components have a known sign and a known ratio.
    t = torch.arange(4096, dtype=torch.float64) / 8000
    x = torch.cos(2 * np.pi * 500 * t + 0.4).float().to(device)
    opts = dict(sr=8000, hop_length=32, fmin=250, n_bins=24)
    if cls in (CQT2010, CQT2010v2, VQT):
        opts["earlydownsample"] = False
    layer = cls(**opts).to(device)
    value = layer(x, output_format=output_format)[0, 12, 16:-16]
    assert value.device == device and value.shape == (97, 2)
    if output_format == "Complex":
        amplitude = value.norm(dim=-1, keepdim=True)
        assert torch.allclose(amplitude, torch.full_like(amplitude, np.sqrt(270) / 2), rtol=1e-3)
        value = value / amplitude
    expected = torch.tensor([np.cos(0.4), np.sin(0.4)], dtype=x.dtype).to(device).expand_as(value)
    assert torch.allclose(value, expected, atol=1e-4)


def test_cqt_1992_v2_log(device):
    # Log sweep case
    fs = 44100
    t = 1
    f0 = 55
    f1 = 22050
    s = np.linspace(0, t, fs * t)
    x = chirp(s, f0, 1, f1, method="logarithmic")
    x = x.astype(dtype=np.float32)

    # Magnitude
    stft = CQT1992v2(
        sr=fs, fmin=55, output_format="Magnitude", n_bins=207, bins_per_octave=24
    ).to(device)
    X = stft(torch.tensor(x, device=device).unsqueeze(0))
    ground_truth = np.load(
        os.path.join(dir_path, "ground-truths/log-sweep-cqt-1992-mag-ground-truth.npy")
    )
    X = torch.log(X + 1e-5)
    assert np.allclose(X.cpu(), ground_truth, rtol=1e-3, atol=1e-3)

    # Complex
    stft = CQT1992v2(
        sr=fs, fmin=55, output_format="Complex", n_bins=207, bins_per_octave=24
    ).to(device)
    X = stft(torch.tensor(x, device=device).unsqueeze(0))
    ground_truth = np.load(
        os.path.join(
            dir_path, "ground-truths/log-sweep-cqt-1992-complex-ground-truth.npy"
        )
    )
    assert np.allclose(X.cpu(), ground_truth, rtol=1e-3, atol=1e-3)
    nonzero = np.hypot(ground_truth[..., 0], ground_truth[..., 1]) > 1e-4

    # Phase
    stft = CQT1992v2(
        sr=fs, fmin=55, output_format="Phase", n_bins=207, bins_per_octave=24
    ).to(device)
    X = stft(torch.tensor(x, device=device).unsqueeze(0))
    ground_truth = np.load(
        os.path.join(
            dir_path, "ground-truths/log-sweep-cqt-1992-phase-ground-truth.npy"
        )
    )
    # The phase is undefined where the CQT is numerically zero, so it is only compared where it is not
    assert np.allclose(X.cpu().numpy()[nonzero], ground_truth[nonzero], rtol=1e-3, atol=1e-3)


def test_cqt_1992_v2_linear(device):
    # Linear sweep case
    fs = 44100
    t = 1
    f0 = 55
    f1 = 22050
    s = np.linspace(0, t, fs * t)
    x = chirp(s, f0, 1, f1, method="linear")
    x = x.astype(dtype=np.float32)

    # Magnitude
    stft = CQT1992v2(
        sr=fs, fmin=55, output_format="Magnitude", n_bins=207, bins_per_octave=24
    ).to(device)
    X = stft(torch.tensor(x, device=device).unsqueeze(0))
    ground_truth = np.load(
        os.path.join(
            dir_path, "ground-truths/linear-sweep-cqt-1992-mag-ground-truth.npy"
        )
    )
    X = torch.log(X + 1e-5)
    assert np.allclose(X.cpu(), ground_truth, rtol=1e-3, atol=1e-3)

    # Complex
    stft = CQT1992v2(
        sr=fs, fmin=55, output_format="Complex", n_bins=207, bins_per_octave=24
    ).to(device)
    X = stft(torch.tensor(x, device=device).unsqueeze(0))
    ground_truth = np.load(
        os.path.join(
            dir_path, "ground-truths/linear-sweep-cqt-1992-complex-ground-truth.npy"
        )
    )
    assert np.allclose(X.cpu(), ground_truth, rtol=1e-3, atol=1e-3)
    nonzero = np.hypot(ground_truth[..., 0], ground_truth[..., 1]) > 1e-4

    # Phase
    stft = CQT1992v2(
        sr=fs, fmin=55, output_format="Phase", n_bins=207, bins_per_octave=24
    ).to(device)
    X = stft(torch.tensor(x, device=device).unsqueeze(0))
    ground_truth = np.load(
        os.path.join(
            dir_path, "ground-truths/linear-sweep-cqt-1992-phase-ground-truth.npy"
        )
    )
    # The phase is undefined where the CQT is numerically zero, so it is only compared where it is not
    assert np.allclose(X.cpu().numpy()[nonzero], ground_truth[nonzero], rtol=1e-3, atol=1e-3)


def test_cqt_2010_v2_log(device):
    # Log sweep case
    fs = 44100
    t = 1
    f0 = 55
    f1 = 22050
    s = np.linspace(0, t, fs * t)
    x = chirp(s, f0, 1, f1, method="logarithmic")
    x = x.astype(dtype=np.float32)

    # Magnitude
    stft = CQT2010v2(
        sr=fs, fmin=55, output_format="Magnitude", n_bins=207, bins_per_octave=24
    ).to(device)
    X = stft(torch.tensor(x, device=device).unsqueeze(0))
    X = torch.log(X + 1e-2)
    #     np.save(os.path.join(dir_path, "ground-truths/log-sweep-cqt-2010-mag-ground-truth", X.cpu())
    ground_truth = np.load(
        os.path.join(dir_path, "ground-truths/log-sweep-cqt-2010-mag-ground-truth.npy")
    )
    assert np.allclose(X.cpu(), ground_truth, rtol=1e-3, atol=1e-3)

    # Complex
    stft = CQT2010v2(
        sr=fs, fmin=55, output_format="Complex", n_bins=207, bins_per_octave=24
    ).to(device)
    X = stft(torch.tensor(x, device=device).unsqueeze(0))
    #     np.save(os.path.join(dir_path, "ground-truths/log-sweep-cqt-2010-complex-ground-truth", X.cpu())
    ground_truth = np.load(
        os.path.join(
            dir_path, "ground-truths/log-sweep-cqt-2010-complex-ground-truth.npy"
        )
    )
    assert np.allclose(X.cpu(), ground_truth, rtol=1e-3, atol=1e-3)


def test_cqt_2010_v2_linear(device):
    # Linear sweep case
    fs = 44100
    t = 1
    f0 = 55
    f1 = 22050
    s = np.linspace(0, t, fs * t)
    x = chirp(s, f0, 1, f1, method="linear")
    x = x.astype(dtype=np.float32)

    # Magnitude
    stft = CQT2010v2(
        sr=fs, fmin=55, output_format="Magnitude", n_bins=207, bins_per_octave=24
    ).to(device)
    X = stft(torch.tensor(x, device=device).unsqueeze(0))
    X = torch.log(X + 1e-2)
    #     np.save(os.path.join(dir_path, "ground-truths/linear-sweep-cqt-2010-mag-ground-truth", X.cpu())
    ground_truth = np.load(
        os.path.join(
            dir_path, "ground-truths/linear-sweep-cqt-2010-mag-ground-truth.npy"
        )
    )
    assert np.allclose(X.cpu(), ground_truth, rtol=1e-3, atol=1e-3)

    # Complex
    stft = CQT2010v2(
        sr=fs, fmin=55, output_format="Complex", n_bins=207, bins_per_octave=24
    ).to(device)
    X = stft(torch.tensor(x, device=device).unsqueeze(0))
    #     np.save(os.path.join(dir_path, "ground-truths/linear-sweep-cqt-2010-complex-ground-truth", X.cpu())
    ground_truth = np.load(
        os.path.join(
            dir_path, "ground-truths/linear-sweep-cqt-2010-complex-ground-truth.npy"
        )
    )
    assert np.allclose(X.cpu(), ground_truth, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("cls", [CQT2010, CQT2010v2])
@pytest.mark.parametrize("hop", [1024, 1148, 1280])
def test_cqt_2010_octave_hop_alignment(hop, device, cls):
    options = dict(sr=48000, n_bins=108, pad_mode="constant",
                   output_format="Complex", verbose=False)
    x = torch.randn(131073, generator=torch.Generator().manual_seed(139)).to(device)
    actual = cls(hop_length=hop, **options).to(device)(x)
    assert actual.shape == (1, 108, 1 + len(x) // hop, 2)

    # Move an interior frame onto the reference grid without changing its audio.
    # Hop 256 has an integer stride at every octave.
    frame = len(x) // (2 * hop)
    center = frame * hop
    shift = -center % 256
    shifted = torch.nn.functional.pad(x, (shift, 0))
    reference = cls(hop_length=256, **options).to(device)(shifted)
    expected = reference[:, :, (center + shift) // 256]
    assert actual[:, :, frame].shape == expected.shape
    assert torch.allclose(actual[:, :, frame], expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("normalization_type", ["librosa", "wrap"])
@pytest.mark.parametrize("basis_norm", [1, 2])
@pytest.mark.parametrize("cls", [CQT2010, CQT2010v2])
def test_cqt2010_early_downsampling_magnitude(device, cls, basis_norm, normalization_type):
    # 220 Hz is 33 semitones above the default fmin of 32.7 Hz.
    x = torch.sin(2 * np.pi * 220 / 22050 * torch.arange(44100)).to(device)
    options = dict(sr=22050, n_bins=48, basis_norm=basis_norm, verbose=False)
    layer = cls(**options).to(device)
    assert layer.downsample_factor > 1
    actual = layer(x, normalization_type=normalization_type)[0, 33]
    reference = cls(earlydownsample=False, **options).to(device)
    expected = reference(x, normalization_type=normalization_type)[0, 33]
    frame = len(expected) // 2
    assert torch.allclose(actual[frame], expected[frame], rtol=1e-2)
    if basis_norm == 1 and normalization_type == "wrap":
        # "wrap" returns the amplitude of the sinusoid.
        assert abs(actual[frame].item() - 1) < 1e-2


@pytest.mark.parametrize("cls", [CQT2010, CQT2010v2, VQT])
def test_octave_layers_apply_window(device, cls):
    x = torch.sin(2 * np.pi * 2489 / 22050 * torch.arange(44100)).to(device)
    options = dict(window="blackmanharris", verbose=False)
    actual = cls(**options).to(device)(x)
    # CQT1992v2 applies the window. Both use the same kernels in the top octave.
    expected = CQT1992v2(**options).to(device)(x)
    frame = actual.shape[-1] // 2
    assert torch.allclose(actual[0, 72:, frame], expected[0, 72:, frame], rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("cls", [CQT1992v2, CQT2010, CQT2010v2, VQT])
def test_cqt_float_and_tuple_windows(device, cls):
    x = torch.randn(22050).to(device)
    with pytest.warns(UserWarning, match="Tuple windows"):
        kaiser = cls(window=("kaiser", 8.0), verbose=False).to(device)(x)
        tukey = cls(window=("tukey", 0.5), verbose=False).to(device)(x)
    with pytest.warns(UserWarning, match="Kaiser window"):
        actual = cls(window=8.0, verbose=False).to(device)(x)
    # A float is the beta of a Kaiser window.
    assert torch.allclose(actual, kaiser)
    assert not torch.allclose(tukey, kaiser)


@pytest.mark.parametrize("sr", [22050, 44100])
@pytest.mark.parametrize("options", [
    dict(),
    dict(n_bins=6),
    dict(n_bins=20, bins_per_octave=24),
    dict(n_bins=30),
    dict(fmax=1500),
    dict(window="blackmanharris"),
    dict(filter_scale=0.5),
], ids=str)
@pytest.mark.parametrize("cls", [CQT2010, CQT2010v2, VQT])
def test_cqt_options_match_cqt1992v2(device, cls, options, sr):
    # Every option must have the same effect as in CQT1992v2.
    options = dict(dict(sr=sr, fmin=110, n_bins=48, verbose=False), **options)
    reference = CQT1992v2(**options).to(device)
    layer = cls(**options).to(device)
    t = torch.arange(2 * sr, dtype=torch.float64) / sr
    n_bins = len(reference.frequencies)
    for i in (0, n_bins // 2, n_bins - 1):
        x = torch.sin(2 * np.pi * reference.frequencies[i] * t).float().to(device)
        actual, expected = layer(x), reference(x)
        assert actual.shape == expected.shape
        frame = expected.shape[-1] // 2
        assert actual[0, :, frame].argmax() == i
        assert torch.allclose(actual[0, i, frame], expected[0, i, frame], rtol=1e-2)
