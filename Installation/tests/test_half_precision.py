import warnings

import pytest
import numpy as np
import torch
from scipy.signal import chirp

from nnAudio.features import (
    MFCC,
    CFP,
    Combined_Frequency_Periodicity,
    MelSpectrogram,
    STFT,
)
from nnAudio.utils import rfft_fn

sr = 22050
t = np.linspace(0, 1, sr, endpoint=False)
x = torch.tensor(chirp(t, f0=110, f1=4000, t1=1, method="logarithmic"), dtype=torch.float32)


def relative_error(out, ref):
    return ((out.float() - ref).abs().max() / ref.abs().max()).item()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rfft_half(device, dtype):
    # An odd length also exercises CUDA builds with restricted half FFT sizes.
    signal = torch.linspace(-1, 1, 62, device=device).view(2, 31).to(dtype)
    signal.requires_grad_()
    out = rfft_fn(signal)
    ref = rfft_fn(signal.detach().float(), 1, onesided=False).to(dtype)
    assert out.shape == (2, 31, 2)
    assert out.device == signal.device and out.dtype == dtype
    assert torch.equal(out.float(), ref.float())
    out.float().square().mean().backward()
    assert torch.isfinite(signal.grad.float()).all()
    assert signal.grad.float().abs().max() > 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("n_fft", [63, 64])
def test_stft_low_precision_gradient(device, dtype, n_fft):
    opts = dict(n_fft=n_fft, hop_length=13, pad_mode="constant", verbose=False)
    layer = STFT(**opts).to(device).to(dtype)
    reference = STFT(**opts).to(device)
    reference.load_state_dict(layer.state_dict())
    wave = torch.randn(3, 527) * 0.1
    wave[1].zero_()
    wave[2].mul_(1e-3)
    wave = wave.to(device).to(dtype).requires_grad_()
    actual = layer(wave, output_format="Complex")
    expected = reference(wave.detach().float(), output_format="Complex")
    assert actual.device == device and actual.dtype == dtype
    assert torch.isfinite(actual.float()).all()
    assert actual[1].float().abs().max() == 0
    for row in (0, 2):
        assert relative_error(actual[row], expected[row]) < (0.01 if dtype == torch.bfloat16 else 0.002)
    actual.float().square().mean().backward()
    assert wave.grad.device == device and torch.isfinite(wave.grad.float()).all()
    assert wave.grad[0].float().abs().max() > 0
    assert wave.grad[1].float().abs().max() == 0


# full-scale audio overflows the float16 mel power spectrum, so float16 uses a quieter signal
mfcc_cases = [(torch.float16, 0.3, 3e-3), (torch.bfloat16, 1.0, 6e-2)]


def reflection_pad_supported(device, dtype):
    try:
        torch.nn.functional.pad(torch.zeros(1, 1, 2, device=device, dtype=dtype), (1, 1), mode="reflect")
    except RuntimeError as exc:
        if dtype == torch.bfloat16 and "not implemented" in str(exc).lower():
            return False
        raise
    return True


@pytest.mark.parametrize("dtype, amplitude, tolerance", mfcc_cases)
@pytest.mark.parametrize("pad_mode", ["constant", "reflect"])
def test_mfcc_half(device, dtype, amplitude, tolerance, pad_mode):
    # STFT pads half input as is on CUDA (it computes in float32 on CPU), and
    # PyTorch 1.6 has no CUDA bfloat16 kernel for reflection padding.
    if device.type == "cuda" and pad_mode == "reflect" and not reflection_pad_supported(device, dtype):
        pytest.skip(f"PyTorch {torch.__version__} has no {dtype} reflection padding on {device}")
    signal = (x * amplitude).to(device).unsqueeze(0)
    ref = MFCC(sr=sr, pad_mode=pad_mode).to(device)(signal)
    out = MFCC(sr=sr, pad_mode=pad_mode).to(device).to(dtype)(signal.to(dtype))
    assert out.device == device
    assert out.dtype == dtype and out.shape == ref.shape
    assert torch.isfinite(out.float()).all()
    assert relative_error(out, ref) < tolerance


# CFP computes in float32, so it must match float32 on the same half-rounded input and buffers
cfp_tolerance = {torch.float16: 1e-3, torch.bfloat16: 8e-3}


def half_and_reference(cls, device, dtype):
    module = cls(fs=sr).to(device).to(dtype)
    reference = cls(fs=sr).to(device)
    reference.load_state_dict({k: v.float() for k, v in module.state_dict().items()})
    signal = x.to(device).to(dtype).unsqueeze(0)
    return module(signal), reference(signal.float())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cfp_half(device, dtype):
    out, ref = half_and_reference(CFP, device, dtype)
    assert out.dtype == dtype and out.shape == ref.shape
    assert torch.isfinite(out.float()).all()
    assert relative_error(out, ref) < cfp_tolerance[dtype]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_combined_frequency_periodicity_half(device, dtype):
    outs, refs = half_and_reference(Combined_Frequency_Periodicity, device, dtype)
    assert len(outs) == len(refs) == 4
    for out, ref in zip(outs, refs):
        assert out.dtype == dtype and out.shape == ref.shape
        assert torch.isfinite(out.float()).all()
        assert relative_error(out, ref) < cfp_tolerance[dtype]


def _is_cpu_autocast_enabled():
    if hasattr(torch, "is_autocast_enabled"):
        try:
            return torch.is_autocast_enabled("cpu")
        except TypeError:
            pass
    if hasattr(torch, "is_autocast_cpu_enabled"):
        return torch.is_autocast_cpu_enabled()
    return False


def _get_cpu_autocast_dtype():
    if hasattr(torch, "get_autocast_dtype"):
        try:
            return torch.get_autocast_dtype("cpu")
        except TypeError:
            pass
    if hasattr(torch, "get_autocast_cpu_dtype"):
        return torch.get_autocast_cpu_dtype()
    return None


def _supported_cpu_autocast_dtypes():
    if not hasattr(torch, "autocast"):
        return []
    supported = []
    for ac_dtype in (torch.float16, torch.bfloat16):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with torch.autocast("cpu", dtype=ac_dtype):
                    if _is_cpu_autocast_enabled() and _get_cpu_autocast_dtype() == ac_dtype:
                        supported.append(ac_dtype)
        except (RuntimeError, TypeError, ValueError):
            pass
    return supported


@pytest.mark.parametrize(
    "dtype, amplitude, tolerance",
    [(torch.float16, 0.3, 5e-3), (torch.bfloat16, 1.0, 6e-2)],
    ids=["float16", "bfloat16"],
)
@pytest.mark.parametrize("output_format", ["Complex", "Magnitude", "Phase"])
def test_stft_half_precision_and_cpu_autocast(
    device, dtype, amplitude, tolerance, output_format
):
    pad_mode = (
        "constant"
        if (device.type == "cuda" and dtype == torch.bfloat16 and not reflection_pad_supported(device, dtype))
        else "reflect"
    )
    layer = STFT(
        n_fft=2048,
        hop_length=512,
        pad_mode=pad_mode,
        output_format=output_format,
        verbose=False,
    ).to(device)
    signal = (x * amplitude).to(device).unsqueeze(0)
    half_signal = signal.to(dtype)

    with torch.no_grad():
        out = layer(half_signal)

    assert out.device == device
    assert out.dtype == dtype
    assert torch.isfinite(out.float()).all()

    if device.type == "cpu":
        with torch.no_grad():
            expected = layer(half_signal.float()).to(dtype)
        assert out.shape == expected.shape
        assert torch.equal(out.float(), expected.float())

        # Full-scale tone overflows float16 STFT magnitude if CPU autocast downgrades conv1d/pow.
        tone = torch.sin(2 * np.pi * 440.0 * torch.linspace(0, 1, sr)).unsqueeze(0).to(dtype)
        with torch.no_grad():
            expected_tone = layer(tone.float()).to(dtype)
            tone_out = layer(tone)
        assert tone_out.device == device
        assert tone_out.dtype == dtype and tone_out.shape == expected_tone.shape
        assert torch.isfinite(tone_out.float()).all()
        assert torch.equal(tone_out.float(), expected_tone.float())

        for ac_dtype in _supported_cpu_autocast_dtypes():
            with torch.autocast("cpu", dtype=ac_dtype):
                with torch.no_grad():
                    ac_out = layer(tone)
                assert _is_cpu_autocast_enabled()
                assert _get_cpu_autocast_dtype() == ac_dtype
            assert not _is_cpu_autocast_enabled()
            assert ac_out.device == device
            assert ac_out.dtype == dtype and ac_out.shape == expected_tone.shape
            assert torch.isfinite(ac_out.float()).all()
            assert torch.equal(ac_out.float(), expected_tone.float())
    else:
        with torch.no_grad():
            ref = layer(signal)
        assert out.shape == ref.shape
        if output_format == "Phase":
            with torch.no_grad():
                mag_ref = layer(signal, output_format="Magnitude")
            mask = mag_ref > 0.05 * mag_ref.max()
            assert mask.any()
            cos_err = (torch.cos(out.float()) - torch.cos(ref))[mask].abs().mean().item()
            sin_err = (torch.sin(out.float()) - torch.sin(ref))[mask].abs().mean().item()
            assert cos_err < tolerance and sin_err < tolerance
        else:
            assert relative_error(out, ref) < tolerance


@pytest.mark.parametrize("cls", [MelSpectrogram, MFCC], ids=["MelSpectrogram", "MFCC"])
@pytest.mark.parametrize(
    "dtype, amplitude, tolerance",
    [(torch.float16, 0.3, 5e-3), (torch.bfloat16, 1.0, 6e-2)],
    ids=["float16", "bfloat16"],
)
def test_mel_and_mfcc_half_precision_and_cpu_autocast(
    device, cls, dtype, amplitude, tolerance
):
    pad_mode = (
        "constant"
        if (device.type == "cuda" and dtype == torch.bfloat16 and not reflection_pad_supported(device, dtype))
        else "reflect"
    )
    layer = cls(sr=sr, pad_mode=pad_mode, trainable_mel=True, verbose=False).to(device)
    signal = (x * amplitude).to(device).unsqueeze(0)
    half_signal = signal.to(dtype)
    if device.type == "cpu":
        half_signal.requires_grad_()

    out = layer(half_signal)

    assert out.device == device
    assert out.dtype == dtype
    assert torch.isfinite(out.float()).all()

    if device.type == "cpu":
        with torch.no_grad():
            expected = layer(half_signal.detach().float()).to(dtype)
        assert out.shape == expected.shape
        assert torch.equal(out.float(), expected.float())
    else:
        with torch.no_grad():
            ref = layer(signal)
        assert out.shape == ref.shape
        assert relative_error(out, ref) < tolerance

    # Native CUDA float16 MFCC _power_to_db underflows amin=1e-10 to 0 in log10 backward.
    if not (device.type == "cuda" and cls is MFCC and dtype == torch.float16):
        mel_basis = layer.mel_basis if cls is MelSpectrogram else layer.melspec_layer.mel_basis
        out.float().square().mean().backward()
        assert mel_basis.grad is not None
        assert mel_basis.grad.device == device
        assert torch.isfinite(mel_basis.grad.float()).all()
        assert mel_basis.grad.float().abs().max() > 0

    if device.type == "cpu":
        assert half_signal.grad is not None
        assert half_signal.grad.device == device
        assert half_signal.grad.dtype == dtype
        assert torch.isfinite(half_signal.grad.float()).all()
        assert half_signal.grad.float().abs().max() > 0

        # Full-scale tone overflows float16 power/mel spectrum if CPU autocast downgrades float32 promotion.
        tone = torch.sin(2 * np.pi * 440.0 * torch.linspace(0, 1, sr)).unsqueeze(0).to(dtype)
        with torch.no_grad():
            expected_tone = layer(tone.float()).to(dtype)
            tone_out = layer(tone)
        assert tone_out.device == device
        assert tone_out.dtype == dtype and tone_out.shape == expected_tone.shape
        assert torch.isfinite(tone_out.float()).all()
        assert torch.equal(tone_out.float(), expected_tone.float())

        for ac_dtype in _supported_cpu_autocast_dtypes():
            with torch.autocast("cpu", dtype=ac_dtype):
                with torch.no_grad():
                    ac_out = layer(tone)
                assert _is_cpu_autocast_enabled()
                assert _get_cpu_autocast_dtype() == ac_dtype
            assert not _is_cpu_autocast_enabled()
            assert ac_out.device == device
            assert ac_out.dtype == dtype and ac_out.shape == expected_tone.shape
            assert torch.isfinite(ac_out.float()).all()
            assert torch.equal(ac_out.float(), expected_tone.float())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["float16", "bfloat16"])
def test_stft_subclass_forward_runs_once(device, dtype):
    class LogMagSTFT(STFT):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return super().forward(x, output_format="Magnitude").float().log1p()

    class TrackedSTFT(STFT):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0

        def forward(self, x, output_format=None):
            self.calls += 1
            return super().forward(x, output_format=output_format).float().abs().log1p()

    class ScaledSTFT(STFT):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0

        def forward(self, x, scale, output_format=None):
            self.calls += 1
            return super().forward(x, output_format=output_format) * scale

    pad_mode = (
        "constant"
        if (device.type == "cuda" and dtype == torch.bfloat16 and not reflection_pad_supported(device, dtype))
        else "reflect"
    )
    options = dict(n_fft=128, hop_length=32, pad_mode=pad_mode, verbose=False)
    plain = STFT(**options).to(device)
    log_mag = LogMagSTFT(**options).to(device)
    tracked = TrackedSTFT(**options).to(device)
    scaled = ScaledSTFT(**options).to(device)
    signal = torch.sin(torch.arange(512).float() * 0.2).to(device=device, dtype=dtype)

    with torch.no_grad():
        expected_log = plain(signal, output_format="Magnitude").float().log1p()
        actual_log = log_mag(signal)
    assert log_mag.calls == 1
    assert actual_log.device == device and actual_log.shape == expected_log.shape
    assert torch.equal(actual_log, expected_log)

    with torch.no_grad():
        expected_tracked = plain(signal, output_format="Complex").float().abs().log1p()
        actual_tracked = tracked(signal, output_format="Complex")
    assert tracked.calls == 1
    assert actual_tracked.device == device and actual_tracked.shape == expected_tracked.shape
    assert torch.equal(actual_tracked, expected_tracked)

    with torch.no_grad():
        expected_scaled = plain(signal, output_format="Complex") * 2.0
        actual_scaled = scaled(signal, 2.0, output_format="Complex")
    assert scaled.calls == 1
    assert actual_scaled.device == device and actual_scaled.dtype == dtype
    assert torch.equal(actual_scaled.float(), expected_scaled.float())


@pytest.mark.parametrize("cls", [MelSpectrogram, MFCC], ids=["MelSpectrogram", "MFCC"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["float16", "bfloat16"])
def test_mel_and_mfcc_subclass_forward_runs_once(device, cls, dtype):
    class ShiftedLayer(cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return super().forward(x).float() + 1.0

    class ScaledLayer(cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0

        def forward(self, x, scale):
            self.calls += 1
            return super().forward(x) * scale

    pad_mode = (
        "constant"
        if (device.type == "cuda" and dtype == torch.bfloat16 and not reflection_pad_supported(device, dtype))
        else "reflect"
    )
    options = dict(sr=sr, n_fft=512, hop_length=128, n_mels=32, pad_mode=pad_mode, verbose=False)
    plain = cls(**options).to(device)
    shifted = ShiftedLayer(**options).to(device)
    scaled = ScaledLayer(**options).to(device)
    torch.manual_seed(0)
    t_sig = torch.linspace(0, 0.1, 1024)
    signal = (torch.sin(2 * np.pi * 440.0 * t_sig) * 0.2 + torch.randn(1024) * 0.05).to(
        device=device, dtype=dtype
    )

    with torch.no_grad():
        expected_shifted = plain(signal).float() + 1.0
        actual_shifted = shifted(signal)
    assert shifted.calls == 1
    assert actual_shifted.device == device and actual_shifted.shape == expected_shifted.shape
    assert torch.equal(actual_shifted, expected_shifted)

    with torch.no_grad():
        expected_scaled = plain(signal) * 2.0
        actual_scaled = scaled(signal, 2.0)
    assert scaled.calls == 1
    assert actual_scaled.device == device and actual_scaled.dtype == dtype
    assert torch.equal(actual_scaled.float(), expected_scaled.float())


@pytest.mark.parametrize("cls", [STFT, MelSpectrogram, MFCC], ids=["STFT", "MelSpectrogram", "MFCC"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["float16", "bfloat16"])
def test_stft_mel_mfcc_half_precision_training_steps(device, cls, dtype):
    if device.type == "cuda" and cls is MFCC and dtype == torch.float16:
        pytest.skip("Native CUDA float16 MFCC _power_to_db backward overflows/underflows")
    pad_mode = (
        "constant"
        if (device.type == "cuda" and dtype == torch.bfloat16 and not reflection_pad_supported(device, dtype))
        else "reflect"
    )
    if cls is STFT:
        layer = STFT(
            n_fft=512,
            hop_length=128,
            pad_mode=pad_mode,
            trainable=True,
            output_format="Complex",
            verbose=False,
        ).to(device)
        tracked_params = [layer.wsin, layer.wcos]
    elif cls is MelSpectrogram:
        layer = MelSpectrogram(
            sr=sr,
            n_fft=512,
            hop_length=128,
            n_mels=32,
            pad_mode=pad_mode,
            trainable_mel=True,
            trainable_STFT=(device.type == "cpu"),
            verbose=False,
        ).to(device)
        tracked_params = [layer.mel_basis]
        if device.type == "cpu":
            tracked_params.extend([layer.stft.wsin, layer.stft.wcos])
    else:
        layer = MFCC(
            sr=sr,
            n_mfcc=13,
            n_fft=512,
            hop_length=128,
            n_mels=32,
            pad_mode=pad_mode,
            trainable_mel=True,
            trainable_STFT=(device.type == "cpu"),
            verbose=False,
        ).to(device)
        tracked_params = [layer.melspec_layer.mel_basis]
        if device.type == "cpu":
            tracked_params.extend(
                [layer.melspec_layer.stft.wsin, layer.melspec_layer.stft.wcos]
            )

    optimizer = torch.optim.SGD(layer.parameters(), lr=1e-4)

    torch.manual_seed(0)
    t_batch = torch.linspace(0, 0.25, 4096)
    base = (
        torch.stack([
            torch.sin(2 * np.pi * 220.0 * t_batch),
            torch.sin(2 * np.pi * 440.0 * t_batch),
        ]) * 0.2
        + torch.randn(2, 4096) * 0.05
    )

    initial_params = [p.detach().clone() for p in tracked_params]
    for _ in range(2):
        optimizer.zero_grad()
        wave = base.to(device=device, dtype=dtype)
        if device.type == "cpu" or cls is STFT:
            wave.requires_grad_()
        strided = wave[:, ::2]
        assert not strided.is_contiguous()

        out = layer(strided)
        assert out.device == device and out.dtype == dtype
        assert out.shape[0] == 2
        assert torch.isfinite(out.float()).all()

        out.float().square().mean().backward()
        for param in tracked_params:
            assert param.grad is not None
            assert param.grad.device == device
            assert torch.isfinite(param.grad.float()).all()
            assert param.grad.float().abs().max() > 0
        if device.type == "cpu" or cls is STFT:
            assert wave.grad is not None
            assert wave.grad.device == device
            assert wave.grad.dtype == dtype
            assert torch.isfinite(wave.grad.float()).all()
            assert wave.grad.float().abs().max() > 0

        optimizer.step()

    for param, initial in zip(tracked_params, initial_params):
        assert not torch.equal(param.detach(), initial)

    if device.type == "cpu":
        # Also verify backward under active CPU autocast restores autocast state and stays finite.
        for ac_dtype in _supported_cpu_autocast_dtypes():
            optimizer.zero_grad()
            wave = base.to(device=device, dtype=dtype).requires_grad_()
            strided = wave[:, ::2]
            with torch.no_grad():
                expected_ac = layer(strided.detach().float()).to(dtype)
            with torch.autocast("cpu", dtype=ac_dtype):
                ac_out = layer(strided)
                assert _is_cpu_autocast_enabled()
                assert _get_cpu_autocast_dtype() == ac_dtype
            assert not _is_cpu_autocast_enabled()
            assert torch.isfinite(ac_out.float()).all()
            assert torch.equal(ac_out.detach().float(), expected_ac.float())
            ac_out.float().square().mean().backward()
            for param in tracked_params:
                assert param.grad is not None
                assert torch.isfinite(param.grad.float()).all()
                assert param.grad.float().abs().max() > 0
            assert wave.grad is not None and wave.grad.dtype == dtype
            assert torch.isfinite(wave.grad.float()).all()
            assert wave.grad.float().abs().max() > 0
