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
def test_vqt_legacy_early_downsampling(hop):
    # Both hops used to select the same factor (16) and buffers as hop 512.
    options = dict(n_bins=36, pad_mode="constant", verbose=False)
    legacy = VQT(hop_length=512, **options).state_dict()
    legacy._metadata[""]["version"] = 1
    layer = VQT(hop_length=hop, **options)
    x = torch.randn(4096, generator=torch.Generator().manual_seed(141))
    expected = layer(x)
    layer.load_state_dict(legacy)
    assert torch.allclose(layer(x), expected)


@pytest.mark.parametrize("normalization_type", ["librosa", "wrap"])
@pytest.mark.parametrize("rate, n_bins", [(44100, 84), (22050, 48)])
def test_vqt_early_downsampling(rate, n_bins, normalization_type):
    x = torch.sin(2 * np.pi * 440 / rate * torch.arange(2 * rate))
    options = dict(sr=rate, n_bins=n_bins, verbose=False)
    layer = VQT(**options)
    assert layer.downsample_factor > 1
    actual = layer(x, normalization_type=normalization_type)
    expected = VQT(earlydownsample=False, **options)(x, normalization_type=normalization_type)
    frame = actual.shape[-1] // 2
    # 440 Hz is 45 semitones above the default fmin of 32.7 Hz
    assert actual[0, :, frame].argmax() == 45
    assert torch.allclose(actual[0, 45, frame], expected[0, 45, frame], rtol=1e-2)


def test_vqt_load_kernels_of_input_rate():
    # Version 2 built the kernels at the input rate, as earlydownsample=False does
    options = dict(sr=44100, verbose=False)
    layer = VQT(**options)
    x = torch.randn(44100, generator=torch.Generator().manual_seed(0))
    expected = layer(x)
    state = layer.state_dict()
    old = VQT(earlydownsample=False, **options).state_dict()
    state.update({k: v for k, v in old.items() if k.startswith("cqt_kernels")})
    state._metadata[""]["version"] = 2
    layer.load_state_dict(state)
    assert torch.allclose(layer(x), expected)


def test_vqt_load_old_kernels_after_another_checkpoint():
    # The result must not depend on the checkpoint that was loaded before
    options = dict(sr=44100, verbose=False)
    expected = VQT(**options).state_dict()
    layer = VQT(**options)
    zeroed = layer.state_dict()
    zeroed.update({k: 0 * v for k, v in zeroed.items() if k.startswith("cqt_kernels")})
    layer.load_state_dict(zeroed)
    old = VQT(earlydownsample=False, **options).state_dict()
    state = VQT(**options).state_dict()
    state.update({k: v for k, v in old.items() if k.startswith("cqt_kernels")})
    state._metadata[""]["version"] = 2
    layer.load_state_dict(state)
    for name, value in layer.state_dict().items():
        assert torch.equal(value, expected[name]), name


def test_vqt_load_keeps_kernels_without_early_downsampling():
    # With hop 441 no version 2 layer downsampled early, so its kernels were right
    options = dict(hop_length=441, n_bins=36, verbose=False)
    state = VQT(**options).state_dict()
    state["cqt_kernels_real_0"] = state["cqt_kernels_real_0"] / 2
    state._metadata[""]["version"] = 2
    layer = VQT(**options)
    layer.load_state_dict(state)
    assert torch.equal(layer.cqt_kernels_real_0, state["cqt_kernels_real_0"])


def test_vqt_load_plain_dict_of_legacy_layer():
    # A dict without metadata counts as version 1, which downsampled early with hop 441
    options = dict(hop_length=441, n_bins=36, verbose=False)
    layer = VQT(**options)
    expected = layer.cqt_kernels_real_0.clone()
    state = dict(layer.state_dict())
    state["cqt_kernels_real_0"] = state["cqt_kernels_real_0"] / 2
    layer.load_state_dict(state)
    assert torch.equal(layer.cqt_kernels_real_0, expected)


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