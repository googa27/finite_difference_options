"""Numerical and input-validation contract of ``fd-options price``."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from finite_difference_options.cli.main import app
from finite_difference_options.validation.black_scholes_parity import black_scholes_call_oracle


def _price(*args: str) -> float:
    result = CliRunner().invoke(app, ["price", *args])
    assert result.exit_code == 0, result.output
    return float(result.output.split("Price:")[1].split()[0])


@pytest.mark.parametrize("option_type", ["Call", "call", "CALL"])
def test_option_type_is_case_insensitive(option_type: str) -> None:
    expected = black_scholes_call_oracle(spot=1.0, strike=1.0, rate=0.05, sigma=0.2, maturity=1.0)
    assert _price("--option-type", option_type) == pytest.approx(expected, abs=5e-4)


@pytest.mark.parametrize("arguments", [["--option-type", "straddle"], ["--s0", "3.5"]])
def test_unknown_option_type_and_off_grid_spot_are_rejected(arguments: list[str]) -> None:
    assert CliRunner().invoke(app, ["price", *arguments]).exit_code == 2


def test_price_is_interpolated_between_grid_nodes() -> None:
    expected = black_scholes_call_oracle(spot=1.01, strike=1.0, rate=0.05, sigma=0.2, maturity=1.0)
    assert _price("--s0", "1.01") == pytest.approx(expected, abs=5e-4)
