"""Check odd/even reconstruction and inverse checkpoints on supported devices."""

import sys
from inspect import signature

import numpy as np
import pytest
import torch

sys.path.insert(0, "./")
from nnAudio.features import STFT, iSTFT
from nnAudio.utils import _TORCH_GTE_1_7


@pytest.fixture(params=["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"])
def device(request, monkeypatch):
    if request.param.startswith("cuda") and hasattr(torch.backends.cudnn, "allow_tf32"):
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    return request.param


@pytest.mark.parametrize("n_fft", [31, 32, 63, 64])
@pytest.mark.parametrize("standalone", [False, True])
def test_inverse_highest_bin(n_fft, standalone, device):
    t = torch.arange(4 * n_fft, dtype=torch.float32, device=device)
    x = torch.cos(2 * np.pi * (n_fft // 2) * t / n_fft).unsqueeze(0)
    options = dict(n_fft=n_fft, hop_length=n_fft // 4, verbose=False)
    transform = STFT(**options, iSTFT=not standalone).to(device)
    spectrum = transform(x, output_format="Complex")
    inverse = iSTFT(**options).to(device) if standalone else transform.inverse
    restored = inverse(spectrum, onesided=True, length=x.shape[-1])
    assert torch.allclose(restored, x, atol=1e-5)


def legacy_state(stft):
    state = stft.state_dict()
    # Older inverse kernels omitted the mirror of the highest positive bin.
    mirror = stft.n_fft // 2 + 1
    for name in ("kernel_sin_inv", "kernel_cos_inv"):
        kernel = state[name]
        state[name] = torch.cat((kernel[:mirror], kernel[mirror + 1 :]))
    return state


@pytest.mark.parametrize("strict", [True, False])
def test_load_checkpoint_from_before_odd_fix(strict, device):
    stft = STFT(n_fft=31, hop_length=7, iSTFT=True, verbose=False).to(device)
    stft.load_state_dict(legacy_state(stft), strict=strict)
    x = torch.randn(1, 8 * 31, device=device)
    spectrum = stft(x, output_format="Complex")
    restored = stft.inverse(spectrum, onesided=True, length=x.shape[-1])
    assert torch.allclose(restored, x, atol=1e-5)


def test_assign_legacy_kernels_on_meta(device):
    if "assign" not in signature(torch.nn.Module.load_state_dict).parameters:
        pytest.skip("load_state_dict does not support assign=True")
    options = dict(n_fft=31, hop_length=7, iSTFT=True, verbose=False)
    original = STFT(**options).to(device).double()
    with torch.device("meta"):
        restored = STFT(**options)
    restored.load_state_dict(legacy_state(original), assign=True)

    for name in ("kernel_sin_inv", "kernel_cos_inv"):
        actual, expected = getattr(restored, name), getattr(original, name)
        assert actual.device == expected.device and actual.dtype == expected.dtype
        assert torch.equal(actual, expected)
    x = torch.randn(1, 8 * 31, device=device, dtype=torch.double)
    assert torch.allclose(restored.inverse(restored(x), length=x.shape[-1]), x, atol=1e-5)


@pytest.mark.parametrize("n_fft", [31, 32])
@pytest.mark.parametrize("trainable", [False, True])
def test_short_window_checkpoint_and_training(n_fft, trainable, device):
    options = dict(n_fft=n_fft, win_length=20, hop_length=5)
    inverse = iSTFT(**options, trainable_window=trainable, verbose=False).to(device)
    state = inverse.state_dict()
    # Standalone iSTFT used to save the unpadded window in double precision.
    state["window_mask"] = torch.hann_window(20, dtype=torch.double).view(1, 20, 1)
    inverse.load_state_dict(state)
    spectrum = torch.randn(1, n_fft // 2 + 1, 10, 2, device=device)
    if trainable:
        before = inverse.window_mask.detach().clone()
        optimizer = torch.optim.SGD(inverse.parameters(), lr=0.1)
        inverse(spectrum, onesided=True).square().sum().backward()
        optimizer.step()
        assert not torch.equal(before, inverse.window_mask)

    assert inverse.window_mask.shape == (1, 20, 1)
    actual = inverse(spectrum, onesided=True, length=46)
    expected = torch.istft(
        torch.view_as_complex(spectrum) if _TORCH_GTE_1_7 else spectrum,
        window=inverse.window_mask.detach().flatten(),
        length=46,
        **options,
    )
    assert torch.allclose(actual, expected, atol=1e-5)


@pytest.mark.parametrize("n_fft, win_length", [(31, 20), (32, 32)])
def test_trainable_window_recomputes_normalization(n_fft, win_length, device):
    options = dict(
        n_fft=n_fft,
        win_length=win_length,
        hop_length=5,
        trainable_window=True,
        verbose=False,
    )
    inverse = iSTFT(**options, refresh_win=False).to(device)
    reference = iSTFT(**options, refresh_win=True).to(device)
    optimizer = torch.optim.SGD(inverse.parameters(), lr=0.1)
    spectrum = torch.randn(1, n_fft // 2 + 1, 10, 2, device=device)

    for _ in range(2):
        reference.load_state_dict(inverse.state_dict())
        optimizer.zero_grad()
        actual = inverse(spectrum, onesided=True)
        actual.square().sum().backward()

        expected = reference(spectrum, onesided=True)
        grad = torch.autograd.grad(expected.square().sum(), reference.window_mask)[0]
        assert torch.allclose(actual, expected)
        assert torch.allclose(inverse.window_mask.grad, grad)
        optimizer.step()


@pytest.mark.parametrize("standalone", [False, True])
def test_fixed_window_reload_invalidates_normalization(standalone, device):
    options = dict(n_fft=32, hop_length=8, verbose=False)
    source = STFT(window="boxcar", iSTFT=True, **options).to(device)
    x = torch.ones(1, 96, device=device)
    spectrum = source(x, output_format="Complex")
    if standalone:
        model = iSTFT(**options).to(device)
        state = iSTFT(window="boxcar", **options).state_dict()
        inverse = model
    else:
        model = STFT(iSTFT=True, **options).to(device)
        state = source.state_dict()
        inverse = model.inverse

    inverse(spectrum, onesided=True, refresh_win=False)  # Cache the Hann window.
    model.load_state_dict(state)
    restored = inverse(spectrum, onesided=True, refresh_win=False)
    assert torch.allclose(restored, x, atol=1e-5)


def test_fixed_window_reuses_normalization(device):
    inverse = iSTFT(n_fft=31, win_length=20, refresh_win=False, verbose=False).to(device)
    spectrum = torch.randn(1, 16, 10, 2, device=device)
    inverse(spectrum, onesided=True)
    cached = inverse.w_sum
    assert cached is not None
    inverse(spectrum, onesided=True)
    assert inverse.w_sum is cached
