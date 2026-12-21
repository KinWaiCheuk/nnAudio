import pytest
import torch

from nnAudio.features import CFP, Combined_Frequency_Periodicity


@pytest.mark.parametrize("layer", [CFP, Combined_Frequency_Periodicity])
@pytest.mark.parametrize("g", [[0.24, 0.6, 1], [0.24, 0.6], [0.24, 0, 1]])
def test_cfp_backward(layer, g):
    torch.manual_seed(0)
    x = torch.randn(2, 8000, requires_grad=True)
    out = layer(fs=16000, g=g)(x)
    Z = out[0] if isinstance(out, tuple) else out
    Z.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0


def test_cfp_gradient_matches_finite_difference():
    torch.manual_seed(0)
    # smooth exponents: the default ones are too steep near zero for finite differences
    layer = CFP(fs=16000, g=[1, 2, 1]).double()
    x = torch.randn(1, 8000, dtype=torch.float64, requires_grad=True)
    direction = torch.randn_like(x)
    layer(x).sum().backward()
    analytic = (x.grad * direction).sum()
    eps = 1e-6
    with torch.no_grad():
        numeric = (
            layer(x + eps * direction).sum() - layer(x - eps * direction).sum()
        ) / (2 * eps)
    assert torch.allclose(analytic, numeric, rtol=1e-3)
