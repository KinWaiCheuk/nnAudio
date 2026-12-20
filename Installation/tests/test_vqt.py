import pytest
import librosa
import torch
# import torchaudio
import sys

sys.path.insert(0, "./")

import os

dir_path = os.path.dirname(os.path.realpath(__file__))

from nnAudio.features import CQT2010v2, VQT, CQT1992v2
import numpy as np
from parameters import *
import warnings

gpu_idx = 0  # Choose which GPU to use

# If GPU is avaliable, also test on GPU
if torch.cuda.is_available():
    device_args = ["cpu", f"cuda:{gpu_idx}"]
else:
    warnings.warn("GPU is not avaliable, testing only on CPU")
    device_args = ["cpu"]

# librosa example audio for testing
y, sr = librosa.load(librosa.ex('choice'), duration=5)

@pytest.mark.parametrize("device", [*device_args])
def test_vqt_gamma_zero(device):
    # print('input shape: ', y2.shape)
    # print('sr: ', sr)

    # nnAudio cqt
    spec = CQT2010v2(sr=sr, verbose=False).to(device)
    C2 = spec(torch.tensor(y).unsqueeze(0).to(device), output_format="Magnitude", normalization_type='librosa')
    C2 = C2.cpu().numpy().squeeze()

    # nnAudio vqt
    spec = VQT(sr=sr, gamma=0, verbose=False).to(device)
    V2 = spec(torch.tensor(y).unsqueeze(0).to(device), output_format="Magnitude", normalization_type='librosa')
    V2 = V2.cpu().numpy().squeeze()

    ## FOR TESTING DIFFERENTS PARAMETERS PURPOSES ONLY

    # # nnAudio cqt
    # spec = CQT1992v2(sr=sr, verbose=False, hop_length=441, n_bins=128, bins_per_octave=24).to(device)
    # C2 = spec(torch.tensor(y).unsqueeze(0).to(device), output_format="Magnitude", normalization_type='librosa')
    # C2 = C2.cpu().numpy().squeeze()

    # # nnAudio vqt
    # spec = VQT(sr=sr, gamma=0, verbose=False, hop_length=441, n_bins=128, bins_per_octave=24).to(device)
    # V2 = spec(torch.tensor(y).unsqueeze(0).to(device), output_format="Magnitude", normalization_type='librosa')
    # V2 = V2.cpu().numpy().squeeze()

    # check mel spect size
    # spec = torchaudio.transforms.MelSpectrogram(
    #     sample_rate=22050,
    #     n_fft=1024,
    #     hop_length=441,
    #     f_min=30,
    #     f_max=11000,
    #     n_mels=128,
    #     mel_scale="slaney",
    #     normalized="frame_length",
    #     power=1,
    # ).to(device)
    # M2 = spec(torch.tensor(y).unsqueeze(0).to(device))
    # M2 = M2.cpu().numpy().squeeze()

    # print('C2 shape: ', C2.shape)
    # print('V2 shape: ', V2.shape)
    # print('V2 shape: ', M2.shape)
    # print('successfully alter vqt hop length')

    assert (C2 == V2).all() == True


@pytest.mark.parametrize("hop, pad_mode", [(65, "constant"), (66, "reflect")])
def test_vqt_octave_hop_alignment(hop, pad_mode):
    # Compare the same impulse relative to an interior frame. Hop 64 divides
    # evenly at all four octaves, whose kernel widths vary with gamma.
    def impulse_frame(stride):
        x = torch.zeros(8193)
        x[63 * stride] = 1
        layer = VQT(sr=8000, fmin=125, n_bins=48, hop_length=stride, gamma=24,
                    pad_mode=pad_mode, output_format="Complex", verbose=False)
        return layer(x)[:, :, 63]

    assert torch.allclose(impulse_frame(hop), impulse_frame(64), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("hop, length", [(3, 128), (441, 22050)])
def test_vqt_gamma_zero_uneven_hop(hop, length):
    options = dict(hop_length=hop, n_bins=36, pad_mode="constant",
                   output_format="Complex", verbose=False)
    x = torch.randn(length, generator=torch.Generator().manual_seed(141))
    actual = VQT(gamma=0, **options)(x)
    assert actual.shape == (1, 36, 1 + length // hop, 2)
    assert torch.allclose(actual, CQT2010v2(**options)(x))


@pytest.mark.parametrize("hop", [96, 441])
@pytest.mark.parametrize("trainable", [False, True])
def test_vqt_legacy_early_downsampling(hop, trainable):
    # Both hops used to select the same factor (16) and buffers as hop 512.
    options = dict(n_bins=36, pad_mode="constant", verbose=False)
    legacy = VQT(hop_length=512, **options).state_dict()
    legacy._metadata[""]["version"] = 1
    layer = VQT(hop_length=hop, trainable=trainable, **options)
    x = torch.randn(4096, generator=torch.Generator().manual_seed(141))
    expected = layer(x).detach()
    layer.load_state_dict(legacy)
    assert torch.allclose(layer(x).detach(), expected)
    if trainable:
        params = list(layer.parameters())
        assert len(params) == 2 * layer.n_octaves
        assert all(p.requires_grad for p in params)


@pytest.mark.parametrize("device", [*device_args])
def test_vqt(device):
    # print('second test')
    for gamma in [0, 1, 2, 5, 10]:

        # librosa vqt
        V1 = np.abs(librosa.vqt(y, sr=sr, gamma=gamma))

        # nnAudio vqt
        spec = VQT(sr=sr, gamma=gamma, verbose=False).to(device)
        V2 = spec(torch.tensor(y).unsqueeze(0).to(device), output_format="Magnitude", normalization_type='librosa')
        V2 = V2.cpu().numpy().squeeze()

        # NOTE: there will still be some diff between librosa and nnAudio vqt values (same as cqt)
        # mainly due to the lengths of both - librosa uses float but nnAudio uses int
        # this test aims to keep the diff range within a baseline threshold
        vqt_diff = np.abs(V1 - V2)

        # print('v1 shape: ', V1.shape)
        # print('v2 shape: ', V2.shape)
        assert np.allclose(V1,V2,1e-3,0.8)


@pytest.mark.parametrize("device", [*device_args])
@pytest.mark.parametrize("hop_length", [64, 65])
def test_vqt_trainable_updates_kernels(device, hop_length):
    # fmin=62.5 and n_bins=35 exercise early downsampling (hop=64) and partial-octave slicing.
    layer = VQT(
        sr=8000,
        fmin=62.5,
        n_bins=35,
        hop_length=hop_length,
        gamma=24,
        trainable=True,
        verbose=False,
    ).to(device)
    params = list(layer.parameters())
    assert len(params) == 2 * layer.n_octaves
    assert all(p.requires_grad for p in params)

    x = torch.randn(1, 2048, generator=torch.Generator().manual_seed(141)).to(device)
    before_params = [p.detach().clone() for p in params]
    before_out = layer(x).detach()

    optimizer = torch.optim.SGD(params, lr=0.1)
    optimizer.zero_grad()
    loss = layer(x).pow(2).sum()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    assert all(p.grad.abs().max().item() > 0 for p in params)

    optimizer.step()
    assert all(not torch.equal(prev, cur) for prev, cur in zip(before_params, params))
    assert not torch.equal(layer(x).detach(), before_out)

    # Zero input in Magnitude mode should remain finite (guards sqrt(x + 1e-8) gradient).
    optimizer.zero_grad()
    layer(torch.zeros_like(x), output_format="Magnitude").sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)


@pytest.mark.parametrize("device", [*device_args])
def test_vqt_trainable_state_dict_compat(device):
    options = dict(
        sr=8000,
        fmin=62.5,
        n_bins=35,
        hop_length=64,
        gamma=24,
        output_format="Complex",
        verbose=False,
    )
    frozen = VQT(trainable=False, **options).to(device)
    trainable = VQT(trainable=True, **options).to(device)

    assert list(frozen.parameters()) == []
    assert set(trainable.state_dict().keys()) == set(frozen.state_dict().keys())

    x = torch.randn(1, 2048, generator=torch.Generator().manual_seed(141)).to(device)
    frozen_out = frozen(x)
    assert torch.equal(trainable(x).detach(), frozen_out)

    # Mutate trainable weights first so loading frozen state_dict must actually restore them.
    with torch.no_grad():
        for p in trainable.parameters():
            p.mul_(0.5)
    mutated_out = trainable(x).detach()
    assert not torch.equal(mutated_out, frozen_out)

    trainable.load_state_dict(frozen.state_dict(), strict=True)
    assert all(p.requires_grad for p in trainable.parameters())
    assert torch.equal(trainable(x).detach(), frozen_out)

    # Loading a trained checkpoint back into a frozen layer preserves updated outputs.
    with torch.no_grad():
        for p in trainable.parameters():
            p.mul_(0.5)
    frozen.load_state_dict(trainable.state_dict(), strict=True)
    assert list(frozen.parameters()) == []
    assert torch.allclose(frozen(x), mutated_out)