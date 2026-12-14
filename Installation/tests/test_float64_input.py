import pytest
import torch

from nnAudio import features

sr = 22050


@pytest.mark.parametrize(
    "name, kwargs",
    [
        ("CQT1992v2", {}),
        ("CQT2010v2", {}),
        ("CQT2010v2", {"hop_length": 500}),  # odd-hop octave path
        ("CQT2010", {}),
        ("VQT", {}),
        ("VQT", {"gamma": 5}),
    ],
)
def test_float64_input_on_float32_module(name, kwargs):
    torch.manual_seed(0)
    x = torch.randn(2, sr, dtype=torch.float64)

    layer = getattr(features, name)(sr=sr, verbose=False, **kwargs)
    out = layer(x)
    assert out.dtype == torch.float64

    # Same result as converting the whole module to float64.
    expected = getattr(features, name)(sr=sr, verbose=False, **kwargs).double()(x)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)

    # The module itself is left in float32 and still accepts float32 input.
    assert layer(x.float()).dtype == torch.float32
