"""Numerical CUDA derivatives and independent input/parameter gradient paths."""

import pytest
import torch

from nnAudio.features import (
    CQT1992, CQT1992v2, CQT2010, CQT2010v2, Gammatonegram, MelSpectrogram,
    MFCC, STFT, VQT, iSTFT,
)


# Small kernels let gradcheck perturb every coefficient in double precision.
# Include an odd FFT with a shorter window, and an uncentered Hamming window
# whose endpoints are nonzero. Uneven octave hops exercise the resampling path.
FOURIER = {
    "centered": dict(n_fft=32, hop_length=7),
    "odd-short": dict(n_fft=63, win_length=47, hop_length=13, pad_mode="constant"),
    "uncentered": dict(n_fft=64, hop_length=16, window="hamming", center=False),
}
OCTAVES = {
    "single-octave": dict(fmin=768, n_bins=6, hop_length=7),
    "even-hop": dict(fmin=384, n_bins=12, hop_length=8, pad_mode="constant"),
    "uneven-hop": dict(fmin=192, n_bins=18, hop_length=15),
}


def _cases():
    for name, options in FOURIER.items():
        fft = dict(options, sr=8000, verbose=False)
        yield name, STFT, fft, dict(trainable=True)
        inverse = {k: v for k, v in fft.items() if k != "pad_mode"}
        yield name, iSTFT, inverse, dict(trainable_kernels=True, trainable_window=True)
        yield name, MelSpectrogram, dict(fft, n_mels=6), dict(trainable_STFT=True, trainable_mel=True)
        yield name, MFCC, dict(fft, n_mels=6, n_mfcc=4), dict(trainable_STFT=True, trainable_mel=True)
        yield name, Gammatonegram, dict(fft, n_bins=6), dict(trainable_STFT=True, trainable_bins=True)
    for name, options in OCTAVES.items():
        cqt = dict(options, sr=4096, bins_per_octave=6)
        both = dict(trainable_CQT=True, trainable_STFT=True)
        yield name, CQT1992, cqt, both
        yield name, CQT1992v2, dict(cqt, verbose=False), dict(trainable=True)
        # Legacy CQT2010 halves its hop at each octave. Keep its derivative
        # checks independent of the uneven-hop frame alignment regression.
        legacy = dict(cqt, earlydownsample=False, verbose=False)
        if name == "uneven-hop":
            legacy["hop_length"] = 16
        yield "three-octaves" if name == "uneven-hop" else name, CQT2010, legacy, both
        yield name, CQT2010v2, dict(cqt, earlydownsample=False, verbose=False), dict(trainable=True)


CASES = [pytest.param(cls, opts, flags, id=cls.__name__ + "-" + name)
         for name, cls, opts, flags in _cases()]


def _input(cls, options, device, length):
    # Use a strided leaf, including the real/imaginary axis for inverse STFT.
    shape = (1, 2 * length)
    if cls is iSTFT:
        shape = (1, options["n_fft"] // 2 + 1, length // options["hop_length"], 4)
    return torch.randn(*shape, dtype=torch.double).to(device)[..., ::2].requires_grad_()


def _kwargs(cls):
    return {"onesided": True} if cls is iSTFT else {}


@pytest.mark.cuda_only
@pytest.mark.parametrize("cls,options,flags", CASES)
def test_cuda_input_and_parameter_gradcheck(device, cls, options, flags):
    try:
        from torch.func import functional_call
    except ImportError:
        try:
            from torch.nn.utils.stateless import functional_call
        except ImportError:
            functional_call = None

    layer = cls(**options, **flags).to(device).double()
    x = _input(cls, options, device, 257)
    params = dict(layer.named_parameters())
    assert params and all(p.requires_grad for p in params.values())
    with torch.no_grad():
        weights = torch.randn_like(layer(x, **_kwargs(cls)))

    def loss(wave, *kernels):
        if functional_call is None:
            # PyTorch 1.6 perturbs the original leaves in place. Verify that
            # the module still sees exactly the parameters being perturbed.
            assert all(p is k for p, k in zip(layer.parameters(), kernels))
            output = layer(wave, **_kwargs(cls))
        else:
            output = functional_call(layer, dict(zip(params, kernels)), (wave,), _kwargs(cls))
        return (output * weights).mean()

    # A random projection covers all bins without materializing a huge Jacobian.
    # MFCC takes a logarithm of small Mel energies. Use a smaller perturbation
    # for its filter weights to reduce finite-difference truncation error.
    eps = 1e-7 if cls is MFCC else 1e-6
    assert torch.autograd.gradcheck(loss, (x, *params.values()), eps=eps, nondet_tol=1e-9)


def _frozen_cases():
    cases = [(name, cls, opts) for name, cls, opts, _ in _cases()]
    for name, opts in OCTAVES.items():
        cases.append((name, VQT, dict(opts, sr=4096, bins_per_octave=6, gamma=15, verbose=False)))
    for name, cls, opts in cases:
        yield pytest.param(cls, opts, id=cls.__name__ + "-" + name)
        if cls is STFT or name in ("uneven-hop", "three-octaves"):
            yield pytest.param(cls, dict(opts, output_format="Phase"), id=cls.__name__ + "-phase-" + name)


@pytest.mark.cuda_only
@pytest.mark.parametrize("cls,options", list(_frozen_cases()))
def test_cuda_frozen_input_double_backward(device, cls, options):
    # Frozen filters still need to propagate gradients to an upstream model.
    layer = cls(**options).to(device).double()
    assert not list(layer.parameters())
    x = _input(cls, options, device, 257 if cls is iSTFT else 1025)
    phase = options.get("output_format") == "Phase"
    if phase:
        with torch.no_grad():
            weights = torch.randn_like(layer(x))

    def loss(wave):
        result = layer(wave, **_kwargs(cls))
        if phase:
            # Avoid the angle discontinuity at +/-pi for STFT. CQTs already
            # return unit vectors, whose squared norm would give zero gradient.
            if cls is STFT:
                result = result.sin()
            return (result * weights).mean()
        return result.square().mean()

    assert torch.autograd.gradcheck(loss, (x,), nondet_tol=1e-9)
    assert torch.autograd.gradgradcheck(loss, (x,), nondet_tol=1e-9)


@pytest.mark.cuda_only
@pytest.mark.parametrize("cls,options,flags", CASES)
def test_cuda_gradient_routes(device, cls, options, flags):
    layer = cls(**options, **flags).to(device).double()
    x = _input(cls, options, device, 513)
    params = list(layer.parameters())
    kwargs = _kwargs(cls)
    with torch.no_grad():
        reference = layer(x, **kwargs)
        assert not reference.requires_grad
    weights = torch.randn_like(reference)
    layer(x, **kwargs).backward(weights)
    assert params
    for tensor in [x] + params:
        assert tensor.grad is not None and tensor.grad.device == device
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().max() > 0

    # Turning off gradients for either side must preserve the other side.
    expected = [p.grad.clone() for p in params]
    for p in params:
        p.grad = None
    layer(x.detach(), **kwargs).backward(weights)
    for p, grad in zip(params, expected):
        assert torch.allclose(p.grad, grad)
        p.grad = None
        p.requires_grad_(False)
    assert not layer(x.detach(), **kwargs).requires_grad
    leaf = x.detach().requires_grad_()
    layer(leaf, **kwargs).backward(weights)
    assert torch.allclose(leaf.grad, x.grad)
    assert all(p.grad is None for p in params)
