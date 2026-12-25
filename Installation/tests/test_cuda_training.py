"""Training on speech and music waveforms at practical sample rates."""

import copy

import pytest
import torch
from torch import nn

from nnAudio.features import MelSpectrogram, STFT
from nnAudio.utils import _TORCH_GTE_1_7


@pytest.mark.cuda_only
@pytest.mark.parametrize("sr,size,window,hop", [
    (16000, 400, 400, 160), (22050, 1023, 801, 220), (44100, 2048, 1764, 441),
    (48000, 1024, 960, 240),
])
@pytest.mark.parametrize("center", [True, False])
def test_cuda_long_stft_matches_native_gradients(device, sr, size, window, hop, center):
    options = dict(n_fft=size, win_length=window, hop_length=hop, center=center)
    transform = STFT(**options, trainable=True, verbose=False).to(device)
    # Interleaved stereo storage. Select the left channel and check that no
    # gradient leaks into the right channel or the other batch members.
    audio = torch.randn(3, 3 * sr + 17, 2).to(device).requires_grad_()
    signal = audio[..., 0]
    native = signal.detach().clone().requires_grad_()
    if _TORCH_GTE_1_7:
        options["return_complex"] = True
    reference = torch.stft(native, window=torch.hann_window(window).to(device), **options)
    if _TORCH_GTE_1_7:
        reference = torch.view_as_real(reference)
    actual = transform(signal, output_format="Complex")
    assert actual.shape == reference.shape
    probe = torch.randn_like(reference[0])
    actual[0].backward(probe)
    reference[0].backward(probe)
    for value, expected in [(actual, reference), (audio.grad[..., 0], native.grad)]:
        assert value.device == device and torch.isfinite(value).all()
        error = (value - expected).abs()
        assert error.norm() < 2e-5 * expected.norm()
        assert error.max() < 5e-5 * expected.abs().max()
    assert audio.grad[1:].abs().max() == 0
    assert audio.grad[..., 1].abs().max() == 0
    for kernel in transform.parameters():
        assert kernel.grad.device == device
        assert torch.isfinite(kernel.grad).all() and kernel.grad.abs().max() > 0


def _scaler():
    # Use a modest initial scale so that the first backward pass is finite on
    # FP16 hardware. Check for skipped steps instead of assuming step() ran.
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", init_scale=128, growth_interval=2)
    return torch.cuda.amp.GradScaler(init_scale=128, growth_interval=2)


def _pipeline(device):
    model = nn.Sequential(
        nn.Conv1d(1, 1, 5, padding=2, bias=False),
        MelSpectrogram(sr=16000, n_fft=400, hop_length=160, n_mels=40,
                       trainable_mel=True, trainable_STFT=True, verbose=False),
        nn.Conv1d(40, 4, 1),
    ).to(device)
    return model, torch.optim.Adam(model.parameters(), lr=1e-4), _scaler()


def _step(pipeline, audio, target, dtype):
    model, optimizer, scaler = pipeline
    model.train()
    optimizer.zero_grad()
    if hasattr(torch, "autocast"):
        ctx = torch.autocast("cuda", dtype=dtype)
    else:
        ctx = torch.cuda.amp.autocast()
    wave = audio.detach().requires_grad_()
    with ctx:
        output = model(wave)
        assert output.dtype == dtype
        loss = (output.float().mean(-1) - target).square().mean()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    for value in [wave, *model.parameters()]:
        assert value.grad.device == audio.device
        assert torch.isfinite(value.grad).all() and value.grad.abs().max() > 0
    scale = scaler.get_scale()
    before = model[1].mel_basis.detach().clone()
    scaler.step(optimizer)
    scaler.update()
    assert scaler.get_scale() >= scale
    assert not torch.equal(before, model[1].mel_basis)
    return output.detach(), wave.grad / scale


@pytest.mark.cuda_only
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
def test_cuda_amp_training_resume(device, dtype):
    if dtype == torch.bfloat16 and not hasattr(torch, "autocast"):
        pytest.skip("This version of CUDA autocast only supports float16")
    with torch.cuda.device(device):
        original = _pipeline(device)
        target = torch.randn(3, 4).to(device)
        _step(original, (torch.randn(3, 1, 16001) * 0.1).to(device), target, dtype)
        resumed = _pipeline(device)
        for saved, fresh in zip(original, resumed):
            fresh.load_state_dict(copy.deepcopy(saved.state_dict()))

        # Alternate lengths across the restore boundary. An evaluation pass
        # must not poison a later training graph or update optimizer state.
        for length in (31999, 8001, 48000):
            audio = (torch.randn(3, 1, length) * 0.1).to(device)
            with torch.no_grad():
                prediction = resumed[0].eval()(audio)
                assert not prediction.requires_grad and torch.isfinite(prediction).all()
            expected = _step(original, audio, target, dtype)
            actual = _step(resumed, audio, target, dtype)
            for a, b in zip(expected, actual):
                assert torch.allclose(a, b, rtol=1e-3, atol=1e-6)
            for a, b in zip(original[0].parameters(), resumed[0].parameters()):
                assert torch.allclose(a, b, rtol=1e-4, atol=1e-6)
            assert original[2].get_scale() == resumed[2].get_scale()
