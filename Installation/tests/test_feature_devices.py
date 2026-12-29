"""Device placement, batch independence, precision and training across transforms."""

import pytest
import torch

from nnAudio.features import (
    CFP, CQT1992, CQT1992v2, CQT2010, CQT2010v2, Combined_Frequency_Periodicity,
    Gammatonegram, MelSpectrogram, MFCC, STFT, VQT, iSTFT,
)


# Keep these small enough to run the same cases on older CUDA hardware.
SPECTRAL = dict(sr=8000, n_fft=128, hop_length=32, verbose=False)
OCTAVES = dict(sr=8000, fmin=250, n_bins=24, hop_length=32)
CFP_OPTIONS = dict(fs=8000, fr=20, hop_length=32, window_size=257, NumPerOct=12)
FEATURES = [
    (STFT, dict(SPECTRAL, output_format="Complex"), 65),
    (MelSpectrogram, dict(SPECTRAL, n_mels=16), 16),
    (Gammatonegram, dict(SPECTRAL, n_bins=16), 16),
    (MFCC, dict(SPECTRAL, n_mels=16, n_mfcc=9), 9),
    (CQT1992, OCTAVES, 24),
    (CQT1992v2, dict(OCTAVES, verbose=False), 24),
    (CQT2010, dict(OCTAVES, earlydownsample=False, verbose=False), 24),
    (CQT2010v2, dict(OCTAVES, hop_length=31, verbose=False), 24),
    (VQT, dict(OCTAVES, hop_length=31, gamma=15, verbose=False), 24),
    (CFP, CFP_OPTIONS, 43),
    (Combined_Frequency_Periodicity, CFP_OPTIONS, 43),
]


def outputs(value):
    return value if isinstance(value, tuple) else (value,)


def compare(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()
    # Batch size and processor can change the kernel and summation order.
    # Bound total error as well as the worst element, including silent inputs.
    delta = (actual - expected).abs()
    assert delta.norm() <= 1e-3 * expected.norm() + 2e-5
    assert delta.max() <= 5e-3 * expected.abs().max() + 2e-5


@pytest.mark.parametrize("cls,options,bins", FEATURES)
def test_feature_batches(device, cls, options, bins):
    layer = cls(**options).to(device)
    assert all(t.device == device for t in layer.state_dict().values())
    # A strided view of an odd-length waveform with independent batch members.
    wave = torch.randn(3, 4098).to(device)[:, ::2]
    wave[1].zero_()
    wave[2].mul_(1e-3)
    assert not wave.is_contiguous()
    actual = outputs(layer(wave))
    assert len(actual) == (4 if cls is Combined_Frequency_Periodicity else 1)
    frames = 1 + wave.size(-1) // options["hop_length"]
    if cls is Combined_Frequency_Periodicity:
        frames -= 2
    shape = (3, bins, frames) + ((2,) if cls is STFT else ())
    for value in actual:
        assert value.device == device and value.dtype == wave.dtype
        assert value.shape == shape
        assert torch.isfinite(value).all()
        assert value[0].abs().max() > 0
        if cls is not MFCC:  # A silent MFCC still has a nonzero DC coefficient.
            assert value[1].abs().max() == 0

    # A loud neighbor must not change e.g. the quiet waveform's MFCC dB range.
    for i in range(len(wave)):
        single = outputs(layer(wave[i].contiguous()))
        for batched, isolated in zip(actual, single):
            compare(batched[i:i + 1], isolated)
    for batched, channel in zip(actual, outputs(layer(wave.unsqueeze(1)))):
        compare(channel, batched)
    with pytest.raises(ValueError):
        layer(wave[:, None, None, :])


@pytest.mark.parametrize("cls,options,bins", FEATURES)
def test_gradient_with_silence(device, cls, options, bins):
    # A clip padded with zeros, next to one that is silent throughout.
    if cls is STFT:
        options = dict(options, output_format="Magnitude")
    layer = cls(**options).to(device)
    wave = torch.randn(2, 4096).to(device)
    wave[0, 2048:] = 0
    wave[1] = 0
    expected = outputs(layer(wave))
    wave.requires_grad_()
    actual = outputs(layer(wave))
    for value, ref in zip(actual, expected):
        assert torch.equal(value, ref)

    loss = sum((value - 1).square().mean() for value in actual)
    grad, = torch.autograd.grad(loss, wave, create_graph=True)
    assert torch.isfinite(grad).all()
    assert grad[0, :2048].abs().max() > 0
    assert grad[1].abs().max() == 0
    # Gradient penalties differentiate a second time. CFP's root compression
    # has no finite second derivative at 0, even for noise.
    if cls not in (CFP, Combined_Frequency_Periodicity):
        second, = torch.autograd.grad(grad.square().sum(), wave)
        assert torch.isfinite(second).all()


@pytest.mark.skipif(not hasattr(torch, "func"), reason="torch.func needs PyTorch 2.0")
@pytest.mark.parametrize("cls,options,bins", FEATURES)
def test_forward_gradient_with_silence(device, cls, options, bins):
    if cls in (CFP, Combined_Frequency_Periodicity):
        pytest.skip("CFP's root compression has no finite forward gradient, even for noise")
    if cls is STFT:
        options = dict(options, output_format="Magnitude")
    layer = cls(**options).to(device)
    wave = torch.randn(2, 4096).to(device)
    wave[0, 2048:] = 0
    wave[1] = 0

    def loss(wave):
        return sum((value - 1).square().mean() for value in outputs(layer(wave)))

    direction = torch.randn_like(wave)
    value, slope = torch.func.jvp(loss, (wave,), (direction,))
    assert torch.equal(value, loss(wave))
    grad = torch.func.grad(loss)(wave)
    assert torch.isfinite(slope)
    torch.testing.assert_close(slope, (grad * direction).sum(), rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("cls,options,bins", FEATURES)
def test_checkpoint_and_precision(device, cls, options, bins):
    # Load a CPU checkpoint into the target, then change the dtype and move back.
    reference = cls(**options)
    wave = torch.randn(2, 1025)
    expected = outputs(reference(wave))
    layer = cls(**options).to(device)
    # Both constructors produce the same filters. Clear the destination so a
    # missing restoration cannot silently reuse its initial weights.
    with torch.no_grad():
        for value in layer.state_dict().values():
            value.zero_()
    layer.load_state_dict(reference.state_dict(), strict=True)
    for dtype in (torch.float32, torch.float64):
        layer.to(dtype=dtype)
        result = outputs(layer(wave.to(device=device, dtype=dtype)))
        for value, ref in zip(result, expected):
            assert value.device == device and value.dtype == dtype
            assert value.size(1) == bins
            compare(value.float().cpu(), ref)
    layer.cpu().float()
    for value, ref in zip(outputs(layer(wave)), expected):
        compare(value, ref)


TRAINABLE = [
    (STFT, dict(SPECTRAL, trainable=True), {"wsin", "wcos"}),
    (iSTFT, dict(SPECTRAL, trainable_kernels=True, trainable_window=True),
     {"kernel_sin", "kernel_cos", "window_mask"}),
    (MelSpectrogram, dict(SPECTRAL, n_mels=16, trainable_mel=True), {"mel_basis"}),
    (MelSpectrogram, dict(SPECTRAL, n_mels=16, trainable_STFT=True), {"stft.wsin", "stft.wcos"}),
    (MelSpectrogram, dict(SPECTRAL, n_mels=16, trainable_mel=True, trainable_STFT=True),
     {"mel_basis", "stft.wsin", "stft.wcos"}),
    (Gammatonegram, dict(SPECTRAL, n_bins=16, trainable_bins=True), {"gammatone_basis"}),
    (MFCC, dict(SPECTRAL, n_mels=16, n_mfcc=9, trainable_mel=True), {"melspec_layer.mel_basis"}),
    (CQT1992, dict(OCTAVES, trainable_CQT=True), {"cqt_kernels_real", "cqt_kernels_imag"}),
    (CQT2010, dict(OCTAVES, trainable_STFT=True, verbose=False), {"wsin", "wcos"}),
    (CQT2010, dict(OCTAVES, trainable_CQT=True, trainable_STFT=True, hop_length=31, verbose=False),
     {"cqt_kernels_real", "cqt_kernels_imag", "wsin", "wcos"}),
    (CQT1992v2, dict(OCTAVES, trainable=True, verbose=False), {"cqt_kernels_real", "cqt_kernels_imag"}),
    (CQT2010v2, dict(OCTAVES, trainable=True, hop_length=31, verbose=False),
     {"cqt_kernels_real", "cqt_kernels_imag"}),
    (VQT, dict(OCTAVES, trainable=True, hop_length=31, gamma=15, verbose=False),
     {"cqt_kernels_real_0", "cqt_kernels_imag_0", "cqt_kernels_real_1", "cqt_kernels_imag_1"}),
]


@pytest.mark.parametrize("cls,options,trainable", TRAINABLE)
def test_two_training_steps(device, cls, options, trainable):
    layer = cls(**options).to(device)
    params = dict(layer.named_parameters())
    assert set(params) == trainable
    frozen = {k: v.clone() for k, v in layer.named_buffers()}
    optimizer = torch.optim.SGD(layer.parameters(), lr=1e-3)
    for length in (1024, 1057):
        wave = torch.randn(2, length).to(device)
        if cls is iSTFT:
            wave = STFT(**SPECTRAL).to(device)(wave, output_format="Complex")
        wave.requires_grad_()
        before = {k: p.detach().clone() for k, p in params.items()}
        optimizer.zero_grad()
        out = layer(wave, onesided=True) if cls is iSTFT else layer(wave)
        assert out.device == device and torch.isfinite(out).all()
        out.square().mean().backward()
        for tensor in (wave, *params.values()):
            assert tensor.grad is not None and tensor.grad.device == device
            assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().max() > 0
        optimizer.step()
        for name, param in params.items():
            assert not torch.equal(param, before[name])
        for name, buf in layer.named_buffers():
            assert torch.equal(frozen[name], buf)


@pytest.mark.parametrize("cls,options,trainable", TRAINABLE)
def test_gradient_finite_difference(device, cls, options, trainable):
    # A CPU/GPU comparison alone cannot detect a backward error shared by both.
    layer = cls(**options).to(device).double()
    wave = torch.randn(1, 1025, dtype=torch.double).to(device)
    if cls is iSTFT:
        wave = STFT(**SPECTRAL).to(device).double()(wave, output_format="Complex")
    wave.requires_grad_()
    params = dict(layer.named_parameters())
    variables = [wave] + [params[name] for name in sorted(trainable)]

    def loss():
        result = layer(wave, onesided=True) if cls is iSTFT else layer(wave)
        return result.square().mean()

    gradients = torch.autograd.grad(loss(), variables)
    directions = [torch.randn_like(v) / v.numel() ** 0.5 for v in variables]
    derivative = sum((g * d).sum() for g, d in zip(gradients, directions))
    step = 1e-6
    with torch.no_grad():
        for v, d in zip(variables, directions):
            v.add_(d * step)
        plus = loss()
        for v, d in zip(variables, directions):
            v.sub_(d * (2 * step))
        minus = loss()
    numerical = (plus - minus) / (2 * step)
    assert torch.allclose(derivative, numerical, rtol=1e-4, atol=1e-7)


@pytest.mark.cuda_only
@pytest.mark.parametrize("cls,options,bins", FEATURES)
def test_cuda_stream_and_data_parallel(device, cls, options, bins):
    # Use the selected GPU as the root, including when it isn't cuda:0.
    ids = [device.index] + [i for i in range(torch.cuda.device_count()) if i != device.index]
    batch = 2 * len(ids) + 1  # uneven scatter when more than one GPU is present
    x = torch.randn(batch, 1025)
    cpu = cls(**options)
    expected = outputs(cpu(x))
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        layer = cls(**options).to(device)
        layer.load_state_dict(cpu.state_dict())
        parallel = torch.nn.DataParallel(layer, device_ids=ids, output_device=device)
        actual = outputs(parallel(x.to(device)))
    stream.synchronize()
    assert len(actual) == len(expected)
    for out, ref in zip(actual, expected):
        assert out.device == device and out.size(1) == bins
        compare(out.cpu(), ref)


@pytest.mark.cuda_only
def test_parallel_stft_round_trip(device):
    ids = [device.index] + [i for i in range(torch.cuda.device_count()) if i != device.index]
    transform = torch.nn.DataParallel(STFT(**SPECTRAL).to(device), device_ids=ids)
    inverse = torch.nn.DataParallel(iSTFT(**SPECTRAL).to(device), device_ids=ids)
    x = torch.randn(2 * len(ids) + 1, 2049).to(device).requires_grad_()
    result = inverse(transform(x, output_format="Complex"), onesided=True, length=x.size(-1))
    assert result.device == device
    assert torch.allclose(result, x, atol=1e-5)
    result.square().sum().backward()
    assert torch.allclose(x.grad, 2 * x, atol=1e-5)


@pytest.mark.cuda_only
@pytest.mark.parametrize("cls,options,trainable", TRAINABLE)
def test_cuda_gradients_match_cpu(device, cls, options, trainable):
    ref = cls(**options)
    target = cls(**options).to(device)
    target.load_state_dict(ref.state_dict())
    signal = torch.randn(2, 1025)
    if cls is iSTFT:
        signal = STFT(**SPECTRAL)(signal, output_format="Complex")

    def differentiate(layer, x):
        x.requires_grad_()
        y = layer(x, onesided=True) if cls is iSTFT else layer(x)
        y.square().mean().backward()
        grads = {key: p.grad for key, p in layer.named_parameters()}
        assert set(grads) == trainable
        return dict(grads, waveform=x.grad)

    cpu_grads = differentiate(ref, signal)
    gpu_grads = differentiate(target, signal.detach().to(device))
    for name, grad in gpu_grads.items():
        assert grad.device == device
        compare(grad.cpu(), cpu_grads[name])


@pytest.mark.cuda_only
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_autocast_backward(device, dtype):
    # AMP checks bfloat16 support on the current device at construction.
    with torch.cuda.device(device):
        if hasattr(torch, "autocast"):
            autocast = torch.autocast("cuda", dtype=dtype)
        else:
            if dtype == torch.bfloat16:
                pytest.skip("Legacy CUDA AMP only supports float16")
            autocast = torch.cuda.amp.autocast()

    layer = MelSpectrogram(**SPECTRAL, n_mels=16, trainable_mel=True, trainable_STFT=True).to(device)
    x = (torch.randn(2, 1025) * 0.1).to(device).requires_grad_()
    with torch.no_grad():
        ref = layer(x)
    with autocast:
        out = layer(x)
        loss = out.float().square().sum()
    assert out.device == device and out.dtype == dtype
    tolerance = 0.03 if dtype == torch.bfloat16 else 0.005
    assert (out.float() - ref).norm() < tolerance * ref.norm()
    loss.backward()
    for tensor in (x, *layer.parameters()):
        assert tensor.grad.device == device
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().max() > 0


@pytest.mark.cuda_only
@pytest.mark.tf32
def test_tf32_mel_and_inverse(device):
    # Cover production convolution and matrix-multiplication settings separately
    # from the IEEE single-precision checks against NumPy and librosa.
    x = torch.randn(2, 2049)
    ref = MelSpectrogram(**SPECTRAL, n_mels=16)(x)
    x = x.to(device)
    mel = MelSpectrogram(**SPECTRAL, n_mels=16).to(device)(x)
    stft = STFT(**SPECTRAL, iSTFT=True).to(device)
    restored = stft.inverse(stft(x), length=x.size(1))
    for actual, expected in [(mel, ref.to(device)), (restored, x)]:
        assert actual.device == device and actual.dtype == torch.float32
        assert actual.shape == expected.shape
        assert (actual - expected).norm() < 0.003 * expected.norm()
