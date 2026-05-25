import pytest

from tools.parity_check import run_noop_parity
from tools.parity_check import run_nearest_sniper_parity


pytest.importorskip("kaggle_environments")


def test_noop_parity_short_cpu():
    mismatches = run_noop_parity(seeds=[7, 8], steps=5, device="cpu")
    assert mismatches == []


def test_nearest_sniper_parity_short_cpu():
    mismatches = run_nearest_sniper_parity(seeds=[7], steps=10, device="cpu")
    assert mismatches == []
