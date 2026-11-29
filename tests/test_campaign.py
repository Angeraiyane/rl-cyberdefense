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
    p = tmp_path / "x.csv"
    p.write_text("step,eval_return_mean\n5000,-10\n", encoding="utf-8")
    assert not rc.is_complete(p, 100000)
    p.write_text("step,eval_return_mean\n100000,-10\n", encoding="utf-8")
    assert rc.is_complete(p, 100000)
