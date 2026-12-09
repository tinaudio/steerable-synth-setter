"""The two integrators advance a known field the way their formulas say."""

import math

import torch

from synth_setter.model import integrate_flow


def _growth(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    # dx/dt = x, whose exact flow over unit time multiplies the state by e.
    return x


def test_euler_integration_of_linear_field_matches_its_closed_form() -> None:
    noise = torch.tensor([[1.0, -2.0, 0.5]])

    sample = integrate_flow(_growth, noise, steps=10, method="euler")

    assert torch.allclose(sample, noise * 1.1**10, rtol=1e-5)


def test_rk4_is_the_default_and_tracks_the_exact_flow_more_closely_than_euler() -> None:
    noise = torch.tensor([[1.0, -2.0, 0.5]])

    default = integrate_flow(_growth, noise, steps=10)
    euler = integrate_flow(_growth, noise, steps=10, method="euler")

    exact = noise * math.e
    assert torch.allclose(default, exact, rtol=1e-5)
    assert (euler - exact).abs().max() > 100 * (default - exact).abs().max()
