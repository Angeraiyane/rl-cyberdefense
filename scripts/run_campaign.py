"""Lance toute la campagne d'expériences : ablation 2^3 + variation du groupe + références.

Campagne principale : FPR = 0,10, les 8 combinaisons (double, dueling, per), graines 0 à 9.
Variation          : FPR = 0,02 et 0,25, DQN de base et Double+Dueling+PER, graines 0 à 9.
Références         : politique aléatoire et heuristique, 100 épisodes d'évaluation par FPR.

Le script peut être interrompu et relancé : un entraînement dont le CSV est complet ET valide
(toutes les colonnes, des nombres, un point d'évaluation à chaque intervalle jusqu'à total_steps)
est sauté ; un CSV absent, incomplet ou malformé est refait. Les CSV d'entraînement et le fichier
des références ne sont écrits à leur place définitive qu'une fois terminés (fichier temporaire puis
remplacement atomique), donc une interruption ne laisse jamais un fichier partiel passer pour valide.
Si au moins un entraînement échoue, les autres vont quand même jusqu'au bout, puis le script
s'arrête avec un code de sortie non nul.

Exemples (depuis la racine du dépôt, venv activé) :
    python scripts/run_campaign.py --list                 # affiche les entraînements prévus
    python scripts/run_campaign.py --smoke                # essai à blanc rapide (dossier séparé)
    python scripts/run_campaign.py --jobs 6               # campagne complète
    python scripts/run_campaign.py --part main --jobs 6   # seulement l'ablation
"""

from __future__ import annotations

import argparse
import copy
import csv
import os
import subprocess
import sys
import time
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MAIN_FPR = 0.10
VARIATION_FPRS = [0.02, 0.25]
VARIATION_CONFIGS = [(False, False, False), (True, True, True)]  # DQN de base, combinaison complète


def csv_name(fpr: float, double: bool, dueling: bool, per: bool, seed: int) -> str:
    # Même convention que train.py : fpr0.1_d0_du0_p0_seed0.csv
    return f"fpr{fpr:g}_d{int(double)}_du{int(dueling)}_p{int(per)}_seed{seed}.csv"


def build_jobs(seeds, part: str):
    jobs = []
    if part in ("all", "main"):
        for (d, du, p), s in product(product([False, True], repeat=3), seeds):
            jobs.append((MAIN_FPR, d, du, p, s))
    if part in ("all", "variation"):
        for fpr, (d, du, p), s in product(VARIATION_FPRS, VARIATION_CONFIGS, seeds):
            jobs.append((fpr, d, du, p, s))
    return jobs


# Colonnes écrites par cyberdef.train ; celles de REQUIRED_FINITE ne peuvent pas être NaN ou infinies.
CSV_COLUMNS = ["step", "eval_return_mean", "eval_return_std", "eval_n_compromised",
               "train_return", "epsilon", "loss"]
REQUIRED_FINITE = ["step", "eval_return_mean", "eval_return_std", "eval_n_compromised"]
BASELINE_COLUMNS = ["fpr", "policy", "eval_seed", "return"]
BASELINE_POLICIES = ["random", "restore_on_alert"]


def is_complete(path: Path, total_steps: int, eval_interval: int | None = None) -> bool:
    """Vrai seulement si le CSV d'un entraînement est complet ET bien formé.

    Toute anomalie (fichier absent, colonne manquante, valeur non numérique, métrique NaN,
    pas qui ne croissent pas, dernier pas différent de total_steps, point d'évaluation manquant)
    renvoie False : l'entraînement sera refait au lieu de faire planter la reprise.
    """
    try:
        if not path.exists():
            return False
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or any(c not in reader.fieldnames for c in CSV_COLUMNS):
                return False
            rows = list(reader)
        if not rows:
            return False
        steps = []
        for row in rows:
            values = {c: float(row[c]) for c in CSV_COLUMNS}        # ValueError si non numérique
            if any(not math.isfinite(values[c]) for c in REQUIRED_FINITE):
                return False
            if not values["step"].is_integer():   # 5000.7 ne doit pas être tronqué en 5000
                return False
            steps.append(int(values["step"]))
        if any(b <= a for a, b in zip(steps, steps[1:])) or steps[-1] != total_steps:
            return False
        if eval_interval and steps != list(range(eval_interval, total_steps + 1, eval_interval)):
            return False
        return True
    except (OSError, ValueError, TypeError, KeyError, csv.Error):
        return False


def baselines_valid(path: Path, config: dict) -> bool:
    """Vrai si baselines.csv contient exactement les épisodes attendus, avec des retours finis."""
    tr = config["training"]
    start, n = int(tr["eval_env_seed_start"]), int(tr["final_eval_episodes"])
    expected_seeds = set(range(start, start + n))
    try:
        if not path.exists():
            return False
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != BASELINE_COLUMNS:
                return False
            seen: dict = {}
            for row in reader:
                key = (float(row["fpr"]), row["policy"])
                if not math.isfinite(float(row["return"])):
                    return False
                seen.setdefault(key, []).append(int(row["eval_seed"]))
        expected_keys = {(f, p) for f in [MAIN_FPR] + VARIATION_FPRS for p in BASELINE_POLICIES}
        return (set(seen) == expected_keys
                and all(sorted(v) == sorted(expected_seeds) for v in seen.values()))
    except (OSError, ValueError, TypeError, KeyError, csv.Error):
        return False


def run_one(job, config: dict, out_dir: str) -> dict:
    """Exécuté dans un processus séparé : un entraînement complet."""
    import torch
    torch.set_num_threads(1)  # 1 cœur par entraînement, sinon les processus se gênent

    from cyberdef.train import train

    fpr, d, du, p, seed = job
    cfg = copy.deepcopy(config)
    cfg["env"]["fpr"] = fpr
    final = Path(out_dir) / csv_name(fpr, d, du, p, seed)
    tmp = final.with_suffix(".csv.part")

    t0 = time.time()
    result = train(cfg, double=d, dueling=du, per=p, seed=seed, out_csv=tmp)
    os.replace(tmp, final)  # n'apparaît sous son vrai nom qu'une fois fini
    last = result["evaluations"][-1]
    return {
        "file": final.name, "fpr": fpr, "double": int(d), "dueling": int(du), "per": int(p),
        "seed": seed, "final_eval_return": last["eval_return_mean"],
        "seconds": round(time.time() - t0, 1),
    }


def run_baselines(config: dict, out_dir: Path) -> None:
    """Retour de chaque épisode d'évaluation pour l'aléatoire et l'heuristique, à chaque FPR."""
    from cyberdef.baselines import RandomPolicy, RestoreOnAlert, evaluate_policy
    from cyberdef.env import CyberDefenseEnv

    tr = config["training"]
    start, n = int(tr["eval_env_seed_start"]), int(tr["final_eval_episodes"])
    seeds = list(range(start, start + n))
    path = out_dir / "baselines.csv"
    tmp = out_dir / "baselines.csv.part"
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(BASELINE_COLUMNS)
        for fpr in [MAIN_FPR] + VARIATION_FPRS:
            env_cfg = dict(config["env"], fpr=fpr)
            env = CyberDefenseEnv(env_cfg)
            for name, pol in [("random", RandomPolicy(env.n_actions, seed=0)),
                              ("restore_on_alert", RestoreOnAlert(env))]:
                for s, r in zip(seeds, evaluate_policy(pol, env_cfg, seeds)):
                    w.writerow([fpr, name, s, r])
    if not baselines_valid(tmp, config):
        raise RuntimeError("Fichier des références incomplet après écriture")
    os.replace(tmp, path)  # n'apparaît sous son vrai nom qu'une fois complet et vérifié
    print(f"Références écrites : {path}")


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "inconnu"


def main() -> int:
    ap = argparse.ArgumentParser(description="Campagne d'expériences complète")
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--seeds", type=int, default=10, help="graines 0 à N-1 (défaut 10)")
    ap.add_argument("--part", choices=["all", "main", "variation"], default="all")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--list", action="store_true", help="affiche les entraînements sans les lancer")
    ap.add_argument("--smoke", action="store_true",
                    help="essai à blanc : 2 configs x 2 graines, 3 000 pas, dans results/smoke/")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    out_dir = ROOT / "results" / "raw"
    jobs = build_jobs(range(args.seeds), args.part)
    if args.smoke:
        out_dir = ROOT / "results" / "smoke"
        config["training"].update(total_steps=3000, eval_interval=1000, eval_episodes=3,
                                  final_eval_episodes=5)
        config["agent"]["epsilon_decay_steps"] = 1000
        jobs = [(MAIN_FPR, False, False, False, s) for s in (0, 1)] + \
               [(MAIN_FPR, True, True, True, s) for s in (0, 1)]
    out_dir.mkdir(parents=True, exist_ok=True)

    total_steps = int(config["training"]["total_steps"])
    eval_interval = int(config["training"]["eval_interval"])
    todo = [j for j in jobs if not is_complete(out_dir / csv_name(*j), total_steps, eval_interval)]
    print(f"{len(jobs)} entraînements prévus, {len(jobs) - len(todo)} déjà faits, "
          f"{len(todo)} à lancer sur {args.jobs} processus.")
    if args.list:
        for j in todo:
            print("  ", csv_name(*j))
        return 0

    if not args.smoke and not baselines_valid(out_dir / "baselines.csv", config):
        run_baselines(config, out_dir)

    failures = run_jobs(todo, config, out_dir, args.jobs, out_dir / "campaign_log.csv", git_commit())
    if failures:
        print(f"{failures} entraînement(s) en échec sur {len(todo)} : relancer la même commande "
              f"refera seulement ceux-là.")
        return 1
    print(f"Campagne terminée : {len(todo)} entraînement(s) réussi(s).")
    return 0


def run_jobs(todo, config: dict, out_dir: Path, n_jobs: int, log_path: Path, commit: str,
             worker=run_one, executor_cls=ProcessPoolExecutor) -> int:
    """Lance les entraînements en parallèle et renvoie le NOMBRE D'ÉCHECS.

    Un échec n'arrête pas les autres entraînements ; il est affiché et compté. `worker` et
    `executor_cls` sont paramétrables pour les tests.
    """
    new_log = not log_path.exists()
    failures = 0
    t0 = time.time()
    with log_path.open("a", newline="", encoding="utf-8") as logf, \
            executor_cls(max_workers=n_jobs) as pool:
        fields = ["finished_at", "git_commit", "file", "fpr", "double", "dueling", "per",
                  "seed", "final_eval_return", "seconds"]
        log = csv.DictWriter(logf, fieldnames=fields)
        if new_log:
            log.writeheader()
        futures = {pool.submit(worker, j, config, str(out_dir)): j for j in todo}
        for k, fut in enumerate(as_completed(futures), 1):
            job = futures[fut]
            try:
                row = fut.result()
            except Exception as e:  # un échec n'arrête pas les autres, mais il est compté
                failures += 1
                print(f"[{k}/{len(todo)}] ÉCHEC {csv_name(*job)} : {e!r}")
                continue
            row.update(finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       git_commit=commit)
            log.writerow(row)
            logf.flush()
            elapsed = (time.time() - t0) / 60
            print(f"[{k}/{len(todo)}] {row['file']} -> {row['final_eval_return']:.2f} "
                  f"({row['seconds']:.0f} s, {elapsed:.0f} min écoulées)")
    return failures


if __name__ == "__main__":
    sys.exit(main())
