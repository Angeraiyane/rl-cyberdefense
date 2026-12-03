import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "run_campaign", Path(__file__).resolve().parents[1] / "scripts" / "run_campaign.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)


def test_campaign_has_120_unique_runs():
    jobs = rc.build_jobs(range(10), "all")
    names = [rc.csv_name(*j) for j in jobs]
    assert len(jobs) == 120 and len(set(names)) == 120


def test_main_part_is_full_2x2x2_factorial_at_reference_fpr():
    jobs = rc.build_jobs(range(10), "main")
    assert len(jobs) == 80
    assert {j[0] for j in jobs} == {0.10}
    assert len({j[1:4] for j in jobs}) == 8


def test_variation_part():
    jobs = rc.build_jobs(range(10), "variation")
    assert len(jobs) == 40
    assert {j[0] for j in jobs} == {0.02, 0.25}
    assert {j[1:4] for j in jobs} == {(False, False, False), (True, True, True)}


def test_file_name_matches_train_convention():
    assert rc.csv_name(0.1, False, True, False, 3) == "fpr0.1_d0_du1_p0_seed3.csv"


def test_incomplete_csv_is_not_skipped(tmp_path):
    header = "step,eval_return_mean,eval_return_std,eval_n_compromised,train_return,epsilon,loss\n"
    p = tmp_path / "x.csv"
    p.write_text(header + "5000,-10,1,1,-10,0.05,0.1\n", encoding="utf-8")
    assert not rc.is_complete(p, 100000)                       # entraînement interrompu
    p.write_text(header + "100000,-10,1,1,-10,0.05,0.1\n", encoding="utf-8")
    assert rc.is_complete(p, 100000)


# ------------------------------------------------ robustesse de la reprise (revue de Babacar)
import csv
import math
from concurrent.futures import ThreadPoolExecutor

import pytest

GOOD_HEADER = "step,eval_return_mean,eval_return_std,eval_n_compromised,train_return,epsilon,loss\n"


def _write(path, header, rows):
    path.write_text(header + "".join(rows), encoding="utf-8")
    return path


def _good_rows(total=20, interval=5):
    return [f"{s},-10.5,3.2,1.0,-12.0,0.05,0.1\n" for s in range(interval, total + 1, interval)]


def test_is_complete_accepts_a_valid_csv(tmp_path):
    p = _write(tmp_path / "ok.csv", GOOD_HEADER, _good_rows())
    assert rc.is_complete(p, 20, 5)


@pytest.mark.parametrize("header,rows,reason", [
    ("step,eval_return_mean\n", ["20,-10\n"], "colonnes manquantes"),
    (GOOD_HEADER, ["5,-10.5,3.2,1.0,-12.0,0.05,0.1\n", "10,abc,3.2,1.0,-12.0,0.05,0.1\n",
                   "15,-10.5,3.2,1.0,-12.0,0.05,0.1\n", "20,-10.5,3.2,1.0,-12.0,0.05,0.1\n"], "valeur non numérique"),
    (GOOD_HEADER, _good_rows()[:-1] + ["20,nan,3.2,1.0,-12.0,0.05,0.1\n"], "métrique NaN"),
    (GOOD_HEADER, _good_rows()[:-1], "dernier pas manquant"),
    (GOOD_HEADER, [_good_rows()[0], _good_rows()[2], _good_rows()[3]], "point d'évaluation manquant"),
    (GOOD_HEADER, [_good_rows()[1], _good_rows()[0], _good_rows()[2], _good_rows()[3]], "pas non croissants"),
    (GOOD_HEADER, _good_rows()[:2] + ["15,-10.5,3.2\n"], "ligne tronquée"),
    (GOOD_HEADER, _good_rows()[:-1] + ["20.4,-10.5,3.2,1.0,-12.0,0.05,0.1\n"], "pas décimal tronqué en 20"),
    (GOOD_HEADER, ["5.5,-10.5,3.2,1.0,-12.0,0.05,0.1\n"] + _good_rows()[1:], "pas décimal en cours de route"),
    (GOOD_HEADER, [], "aucune ligne"),
    ("", [], "fichier vide"),
])
def test_is_complete_rejects_malformed_csv(tmp_path, header, rows, reason):
    p = _write(tmp_path / "bad.csv", header, rows)
    assert not rc.is_complete(p, 20, 5), reason


def test_all_campaign_results_are_complete_and_valid():
    import yaml
    cfg = yaml.safe_load((rc.ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
    tr = cfg["training"]
    raw = rc.ROOT / "results" / "raw"
    jobs = rc.build_jobs(range(10), "all")
    if not all((raw / rc.csv_name(*j)).exists() for j in jobs):
        pytest.skip("résultats de la campagne absents")
    assert all(rc.is_complete(raw / rc.csv_name(*j), int(tr["total_steps"]), int(tr["eval_interval"])) for j in jobs)
    assert rc.baselines_valid(raw / "baselines.csv", cfg)


def _small_config():
    return {"env": {}, "training": {"eval_env_seed_start": 900000, "final_eval_episodes": 2}}


def test_baselines_are_written_atomically_and_validated(tmp_path):
    cfg = _small_config()
    rc.run_baselines(cfg, tmp_path)
    assert rc.baselines_valid(tmp_path / "baselines.csv", cfg)
    assert not (tmp_path / "baselines.csv.part").exists()


def test_interrupted_baselines_leave_no_valid_looking_file(tmp_path, monkeypatch):
    import cyberdef.baselines as bl
    calls = {"n": 0}
    real = bl.evaluate_policy

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:                      # coupure au milieu de l'écriture
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(bl, "evaluate_policy", flaky)
    with pytest.raises(KeyboardInterrupt):
        rc.run_baselines(_small_config(), tmp_path)
    assert not (tmp_path / "baselines.csv").exists()          # rien sous le vrai nom
    assert not rc.baselines_valid(tmp_path / "baselines.csv.part", _small_config())


def test_partial_baselines_file_is_detected(tmp_path):
    p = _write(tmp_path / "baselines.csv", "fpr,policy,eval_seed,return\n",
               ["0.1,random,900000,-40.0\n"])
    assert not rc.baselines_valid(p, _small_config())


def _fake_worker(job, config, out_dir):
    fpr, d, du, p, seed = job
    if seed == 1:
        raise RuntimeError("entraînement en échec simulé")
    return {"file": rc.csv_name(*job), "fpr": fpr, "double": int(d), "dueling": int(du), "per": int(p),
            "seed": seed, "final_eval_return": -1.0, "seconds": 0.0}


def test_run_jobs_counts_failures_and_finishes_the_others(tmp_path):
    jobs = [(0.1, False, False, False, s) for s in range(4)]
    log = tmp_path / "log.csv"
    failures = rc.run_jobs(jobs, {}, tmp_path, 2, log, "abc",
                           worker=_fake_worker, executor_cls=ThreadPoolExecutor)
    assert failures == 1
    with log.open(encoding="utf-8") as f:
        done = sorted(int(r["seed"]) for r in csv.DictReader(f))
    assert done == [0, 2, 3]                     # les autres sont allés au bout


def test_main_exits_nonzero_when_a_run_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "base.yaml").write_text(
        "env: {}\nagent: {epsilon_decay_steps: 10}\ntraining: {total_steps: 10, eval_interval: 5, "
        "eval_episodes: 1, final_eval_episodes: 1, eval_env_seed_start: 900000}\n", encoding="utf-8")
    monkeypatch.setattr(rc, "run_jobs", lambda *a, **k: 2)
    monkeypatch.setattr("sys.argv", ["run_campaign.py", "--smoke", "--config",
                                     str(tmp_path / "configs" / "base.yaml")])
    assert rc.main() == 1
    monkeypatch.setattr(rc, "run_jobs", lambda *a, **k: 0)
    assert rc.main() == 0
