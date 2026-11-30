import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "analyze", Path(__file__).resolve().parents[1] / "scripts" / "analyze.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)


def test_factorial_effects_recover_known_effects():
    # Dueling +5, PER -30, aucun autre effet, aucune variance : les effets doivent être exacts.
    cells = {(d, du, p): np.full(10, -20.0 + 5 * du - 30 * p)
             for d in (0, 1) for du in (0, 1) for p in (0, 1)}
    eff = {e["term"]: e for e in an.factorial_effects(cells, np.random.default_rng(0), n_boot=200)}
    assert eff["Dueling"]["effect"] == 5.0
    assert eff["PER"]["effect"] == -30.0
    assert eff["Double"]["effect"] == 0.0
    assert eff["Double × Dueling"]["effect"] == 0.0
    assert len(eff) == 7


def test_interaction_by_hand():
    # Dueling n'aide (+10) que si PER est présent : effet principal +5, interaction Dueling×PER +5.
    cells = {(d, du, p): np.full(5, 10.0 * du * p) for d in (0, 1) for du in (0, 1) for p in (0, 1)}
    eff = {e["term"]: e["effect"] for e in an.factorial_effects(cells, np.random.default_rng(0), n_boot=50)}
    assert eff["Dueling"] == 5.0 and eff["PER"] == 5.0 and eff["Dueling × PER"] == 5.0


def test_bootstrap_ci_contains_mean_and_shrinks():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 10)
    lo, hi = an.bootstrap_ci(x, rng)
    assert lo < x.mean() < hi
    lo2, hi2 = an.bootstrap_ci(np.tile(x, 10), rng)
    assert hi2 - lo2 < hi - lo


def test_holm_correction():
    # Exemple classique : p = 0.01, 0.04, 0.03 -> 0.03, 0.06, 0.06
    assert np.allclose(an.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_permutation_test_detects_and_ignores():
    rng = np.random.default_rng(2)
    assert an.permutation_test(np.zeros(10), np.full(10, 5.0) + rng.normal(0, 0.1, 10), rng, 2000) < 0.01
    assert an.permutation_test(rng.normal(0, 1, 10), rng.normal(0, 1, 10), rng, 2000) > 0.01
