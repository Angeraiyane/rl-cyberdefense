import importlib.util
from pathlib import Path

import numpy as np
import pytest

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


# ------------------------------------------------ analyse appariée par graine
def test_paired_bootstrap_preserves_pairing():
    # b = a + 5 graine par graine, avec une énorme variation entre graines :
    # l'IC apparié doit être exactement [5 ; 5], l'IC indépendant beaucoup plus large.
    rng = np.random.default_rng(0)
    a = np.array([-100.0, -50, 0, 50, 100, -80, -20, 20, 80, 10])
    b = a + 5
    lo, hi = an.paired_bootstrap_diff(a, b, rng, n_boot=500)
    assert lo == 5.0 and hi == 5.0


def test_sign_flip_exact_values():
    # 10 différences toutes positives : seules 2 combinaisons de signes sur 1024 sont aussi extrêmes.
    d = np.arange(1.0, 11.0)
    assert an.sign_flip_test(np.zeros(10), d) == 2 / 1024
    # Différences symétriques : moyenne nulle, toutes les combinaisons sont au moins aussi extrêmes.
    assert an.sign_flip_test(np.zeros(4), np.array([1.0, -1.0, 2.0, -2.0])) == 1.0


def test_paired_factorial_ci_removes_seed_variation():
    # Un fort effet graine commun à toutes les cellules + un effet Dueling de +5 :
    # l'IC apparié de Dueling est très étroit, l'IC indépendant ne l'est pas.
    seed = np.linspace(-50, 50, 10)
    cells = {(d, du, p): seed + 5 * du for d in (0, 1) for du in (0, 1) for p in (0, 1)}
    paired = an.factorial_effects_paired(cells, np.random.default_rng(0), n_boot=500)
    indep = {e["term"]: e for e in an.factorial_effects(cells, np.random.default_rng(0), n_boot=500)}
    lo, hi = paired["Dueling"]
    assert abs(lo - 5) < 1e-9 and abs(hi - 5) < 1e-9
    assert indep["Dueling"]["ci_high"] - indep["Dueling"]["ci_low"] > 5


def test_seed_effect_diagnostic():
    rng = np.random.default_rng(3)
    seed = np.linspace(-50, 50, 10)
    shared = {c: seed + rng.normal(0, 1, 10) for c in range(8)}
    indep = {c: rng.normal(0, 10, 10) for c in range(8)}
    assert an.seed_effect_diagnostic(shared)["F_seed"] > 100
    assert an.seed_effect_diagnostic(shared)["mean_corr"] > 0.9
    assert an.seed_effect_diagnostic(indep)["F_seed"] < 5


# ------------------------------------------------ association explicite par graine
def _runs(pairs):
    return [{"seed": s, "final": v} for s, v in pairs]


def test_pair_by_seed_matches_seeds_not_positions():
    # Même graines, mais dans un ORDRE différent : chaque valeur doit rester avec sa graine.
    a = _runs([(0, 10.0), (1, 20.0), (2, 30.0)])
    b = _runs([(2, 33.0), (0, 11.0), (1, 22.0)])
    pa, pb, seeds = an.pair_by_seed(a, b)
    assert seeds == [0, 1, 2]
    assert pa.tolist() == [10.0, 20.0, 30.0] and pb.tolist() == [11.0, 22.0, 33.0]


def test_pair_by_seed_with_different_seed_sets_keeps_only_common_seeds():
    a = _runs([(0, 1.0), (1, 2.0), (2, 3.0), (5, 9.0)])
    b = _runs([(1, 20.0), (2, 30.0), (3, 40.0)])
    pa, pb, seeds = an.pair_by_seed(a, b)
    assert seeds == [1, 2]
    assert pa.tolist() == [2.0, 3.0] and pb.tolist() == [20.0, 30.0]


def test_pair_by_seed_refuses_impossible_pairing():
    with pytest.raises(ValueError):
        an.pair_by_seed(_runs([(0, 1.0)]), _runs([(1, 1.0)]))             # aucune graine commune
    with pytest.raises(ValueError):
        an.pair_by_seed(_runs([(0, 1.0), (0, 2.0)]), _runs([(0, 1.0)]))   # graine en double


def test_pair_cells_by_seed_uses_seeds_common_to_all_configurations():
    groups = {"A": _runs([(0, 1.0), (1, 2.0), (2, 3.0)]),
              "B": _runs([(2, 30.0), (1, 20.0)]),
              "C": _runs([(1, 200.0), (2, 300.0), (7, 0.0)])}
    cells, seeds = an.pair_cells_by_seed(groups)
    assert seeds == [1, 2]
    assert cells["A"].tolist() == [2.0, 3.0]
    assert cells["B"].tolist() == [20.0, 30.0]
    assert cells["C"].tolist() == [200.0, 300.0]


def test_pair_cells_by_seed_refuses_duplicate_seeds():
    # Une graine en double dans UNE configuration doit lever une erreur, et non être écrasée en silence.
    groups = {"A": _runs([(0, 1.0), (1, 2.0)]),
              "B": _runs([(0, 10.0), (1, 20.0), (1, 99.0)])}
    with pytest.raises(ValueError):
        an.pair_cells_by_seed(groups)


def test_finals_by_seed():
    assert an.finals_by_seed(_runs([(3, 1.5), (0, 2.5)])) == {3: 1.5, 0: 2.5}
    with pytest.raises(ValueError):
        an.finals_by_seed(_runs([(3, 1.5), (3, 2.5)]))


def test_main_refuses_two_files_for_the_same_run(tmp_path, monkeypatch):
    # « fpr0.1 » et « fpr0.10 » désignent la même configuration : deux fichiers pour la graine 0
    # doivent arrêter l'analyse au lieu de compter cet entraînement deux fois.
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in ("fpr0.1_d0_du0_p0_seed0.csv", "fpr0.10_d0_du0_p0_seed0.csv"):
        (raw / name).write_text("step,eval_return_mean\n100000,-10\n", encoding="utf-8")
    monkeypatch.setattr(an, "RAW", raw)
    monkeypatch.setattr(an, "OUT", tmp_path / "analysis")
    monkeypatch.setattr(an, "FIG", tmp_path / "figures")
    monkeypatch.setattr(an.load_runs, "__defaults__", (raw,))
    monkeypatch.setattr(an.load_baselines, "__defaults__", (raw / "baselines.csv",))
    with pytest.raises(ValueError):
        an.main()
