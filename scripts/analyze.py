"""Analyse statistique de la campagne : tableaux et figures du rapport.

Lit results/raw/*.csv (un fichier par entraînement) et results/raw/baselines.csv, puis écrit :
    results/analysis/final_performance.csv   performance finale par configuration, IC 95 % bootstrap
    results/analysis/effects.csv             effets principaux et interactions du plan 2^3
    results/analysis/comparisons.csv         comparaisons prévues, tests de permutation, correction de Holm
    results/analysis/variation.csv           variation du taux de fausses alertes
    results/analysis/summary.md              résumé lisible de tout ce qui précède
    results/figures/fig_*.png                figures du rapport

Analyse principale : échantillons traités comme indépendants. La note de cadrage (docs/) annonçait
le bootstrap sur les graines, les tests de permutation et la correction de Holm, sans préciser
apparié ou non apparié ; cette version indépendante était codée avant de voir les résultats.
Analyse de sensibilité (ajoutée après relecture) : les mêmes graines 0 à 9 servent à toutes les
configurations, on refait donc les comparaisons en APPARIANT par graine (bootstrap apparié, test
exact par inversion de signe) et on mesure si la graine crée réellement une ressemblance entre
configurations (corrélation, test F de l'effet graine).

Toutes les statistiques prennent la GRAINE comme unité : chaque entraînement donne un seul
nombre (retour moyen sur 100 épisodes d'évaluation à la fin), et c'est sur ces 10 nombres
par configuration qu'on calcule moyennes, intervalles et tests. Le tirage aléatoire du
bootstrap et des permutations est lui aussi fixé (graine 2026) : l'analyse se relance à l'identique.

Usage (depuis la racine du dépôt) :
    python scripts/analyze.py
"""

from __future__ import annotations

import csv
import itertools
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "analysis"
FIG = ROOT / "results" / "figures"

N_BOOT = 10_000
N_PERM = 20_000
RNG_SEED = 2026
MAIN_FPR = 0.1
FACTORS = ("double", "dueling", "per")
NAME_RE = re.compile(r"fpr([\d.]+)_d(\d)_du(\d)_p(\d)_seed(\d+)\.csv$")


# ----------------------------------------------------------------- chargement
def load_runs(raw_dir: Path = RAW) -> list[dict]:
    """Un dictionnaire par entraînement : facteurs, graine, courbe, score final, aire sous la courbe."""
    runs = []
    for path in sorted(raw_dir.glob("fpr*_seed*.csv")):
        m = NAME_RE.search(path.name)
        if not m:
            continue
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        steps = np.array([float(r["step"]) for r in rows])
        curve = np.array([float(r["eval_return_mean"]) for r in rows])
        runs.append({
            "fpr": float(m.group(1)), "double": int(m.group(2)), "dueling": int(m.group(3)),
            "per": int(m.group(4)), "seed": int(m.group(5)),
            "steps": steps, "curve": curve,
            "final": float(curve[-1]),          # 100 épisodes d'évaluation au dernier pas
            "auc": float(curve.mean()),         # moyenne de la courbe = vitesse d'apprentissage
        })
    return runs


def load_baselines(path: Path = RAW / "baselines.csv") -> dict:
    """{(fpr, politique): tableau des retours par épisode d'évaluation}."""
    out: dict = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault((float(r["fpr"]), r["policy"]), []).append(float(r["return"]))
    return {k: np.array(v) for k, v in out.items()}


# ----------------------------------------------------------------- statistiques
def bootstrap_ci(x, rng, n_boot: int = N_BOOT, level: float = 0.95):
    """IC percentile de la moyenne, en rééchantillonnant les valeurs avec remise."""
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def contrast_effect(cells: dict, signs: dict) -> float:
    """Effet factoriel = moyenne des cellules de signe + moins moyenne des cellules de signe -."""
    plus = [np.mean(cells[c]) for c in cells if signs[c] > 0]
    minus = [np.mean(cells[c]) for c in cells if signs[c] < 0]
    return float(np.mean(plus) - np.mean(minus))


def factorial_effects(cells: dict, rng, n_boot: int = N_BOOT) -> list[dict]:
    """Effets principaux, interactions d'ordre 2 et 3 du plan 2^3, avec IC bootstrap.

    `cells` : {(double, dueling, per): tableau des scores par graine}. Codage ±1 : un effet
    principal = moyenne des 4 configurations AVEC le composant moins celle des 4 SANS.
    Une interaction AB = moitié de (effet de A quand B est présent − effet de A quand B est absent).
    """
    terms = []
    for k in (1, 2, 3):
        for combo in itertools.combinations(range(3), k):
            terms.append(combo)
    keys = list(cells)
    # Rééchantillonnage indépendant des graines dans chaque cellule (même tirage pour tous les effets).
    boot_means = {c: np.asarray(cells[c])[rng.integers(0, len(cells[c]), size=(n_boot, len(cells[c])))].mean(axis=1)
                  for c in keys}
    results = []
    for combo in terms:
        signs = {c: int(np.prod([1 if c[i] else -1 for i in combo])) for c in keys}
        est = contrast_effect(cells, signs)
        plus = np.mean([boot_means[c] for c in keys if signs[c] > 0], axis=0)
        minus = np.mean([boot_means[c] for c in keys if signs[c] < 0], axis=0)
        boot = plus - minus
        name = " × ".join(("Double", "Dueling", "PER")[i] for i in combo)
        results.append({"term": name, "order": len(combo), "effect": est,
                        "ci_low": float(np.quantile(boot, 0.025)),
                        "ci_high": float(np.quantile(boot, 0.975))})
    return results


def permutation_test(a, b, rng, n_perm: int = N_PERM) -> float:
    """p-valeur bilatérale de la différence des moyennes (b − a), par permutation des étiquettes."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = abs(b.mean() - a.mean())
    pooled = np.concatenate([a, b])
    n = len(a)
    count = 0
    for _ in range(n_perm):
        p = rng.permutation(pooled)
        if abs(p[n:].mean() - p[:n].mean()) >= obs - 1e-12:
            count += 1
    return (count + 1) / (n_perm + 1)


def holm(pvals: list[float]) -> list[float]:
    """Correction de Holm-Bonferroni (p-valeurs ajustées, monotones)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj.tolist()


def finals_by_seed(runs: list[dict]) -> dict:
    """{graine: retour final} pour UNE configuration. Une graine en double est une erreur :
    un dictionnaire l'écraserait en silence et fausserait l'appariement."""
    d = {}
    for r in runs:
        if r["seed"] in d:
            raise ValueError(f"Graine {r['seed']} en double dans une même configuration")
        d[r["seed"]] = r["final"]
    return d


def pair_by_seed(runs_a: list[dict], runs_b: list[dict]):
    """Associe explicitement les entraînements de deux configurations PAR GRAINE.

    Renvoie (a, b, graines) : a[i] et b[i] viennent de la même graine graines[i].
    Si les deux ensembles de graines diffèrent, seules les graines communes sont gardées
    (avec un avertissement) ; s'il n'y en a aucune, l'appariement est impossible (ValueError).
    Une graine présente deux fois dans une même configuration est une erreur (ValueError).
    """
    da, db = finals_by_seed(runs_a), finals_by_seed(runs_b)
    common = sorted(set(da) & set(db))
    if not common:
        raise ValueError("Aucune graine commune : appariement impossible")
    if set(da) != set(db):
        print(f"Avertissement : graines différentes ({sorted(da)} / {sorted(db)}), "
              f"appariement sur les {len(common)} graines communes.")
    return (np.array([da[k] for k in common]), np.array([db[k] for k in common]), common)


def pair_cells_by_seed(group_runs: dict):
    """Version à plusieurs configurations : {clé: liste d'entraînements} -> ({clé: tableau}, graines),
    tous les tableaux étant indexés par les MÊMES graines (celles communes à toutes les configurations)."""
    by_seed = {key: finals_by_seed(rs) for key, rs in group_runs.items()}   # lève si doublon
    seed_sets = [set(d) for d in by_seed.values()]
    common = sorted(set.intersection(*seed_sets))
    if not common:
        raise ValueError("Aucune graine commune à toutes les configurations")
    if any(ss != set(common) for ss in seed_sets):
        print(f"Avertissement : ensembles de graines différents, appariement sur {common}.")
    out = {key: np.array([d[k] for k in common]) for key, d in by_seed.items()}
    return out, common


def paired_bootstrap_diff(a, b, rng, n_boot: int = N_BOOT):
    """IC de la moyenne des différences b − a, en tirant les MÊMES graines pour a et b."""
    d = np.asarray(b, float) - np.asarray(a, float)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def sign_flip_test(a, b, rng=None, n_perm: int = N_PERM) -> float:
    """Test apparié par inversion de signe des différences par graine (bilatéral).

    Sous l'hypothèse nulle, chaque différence b_i − a_i a autant de chances d'être positive que
    négative. Exact (les 2^n combinaisons) jusqu'à n = 16, Monte-Carlo au-delà.
    """
    d = np.asarray(b, float) - np.asarray(a, float)
    obs = abs(d.mean())
    n = len(d)
    if n <= 16:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
        stats = np.abs((signs * d).mean(axis=1))
        return float((stats >= obs - 1e-12).mean())
    rng = rng or np.random.default_rng(RNG_SEED)
    signs = rng.choice((1.0, -1.0), size=(n_perm, n))
    stats = np.abs((signs * d).mean(axis=1))
    return float((np.sum(stats >= obs - 1e-12) + 1) / (n_perm + 1))


def factorial_effects_paired(cells: dict, rng, n_boot: int = N_BOOT) -> dict:
    """IC des effets factoriels avec un bootstrap APPARIÉ : un seul tirage de graines, appliqué
    à toutes les cellules (les tableaux de `cells` doivent être rangés par graine)."""
    keys = list(cells)
    n = len(cells[keys[0]])
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = {c: np.asarray(cells[c])[idx].mean(axis=1) for c in keys}
    out = {}
    for k in (1, 2, 3):
        for combo in itertools.combinations(range(3), k):
            signs = {c: int(np.prod([1 if c[i] else -1 for i in combo])) for c in keys}
            plus = np.mean([boot_means[c] for c in keys if signs[c] > 0], axis=0)
            minus = np.mean([boot_means[c] for c in keys if signs[c] < 0], axis=0)
            name = " × ".join(("Double", "Dueling", "PER")[i] for i in combo)
            out[name] = (float(np.quantile(plus - minus, 0.025)), float(np.quantile(plus - minus, 0.975)))
    return out


def seed_effect_diagnostic(cells: dict) -> dict:
    """La graine crée-t-elle une ressemblance entre configurations ?

    Renvoie la corrélation moyenne (min, max) entre configurations à travers les graines, et le
    F d'une analyse de variance à deux facteurs sans répétition (configuration × graine).
    Un F proche de 1 et des corrélations proches de 0 indiquent qu'aucun effet graine n'est
    DÉTECTABLE : avec peu de graines, cela ne prouve pas qu'il est absent, et l'appariement
    peut rester utile. C'est un indice, pas une démonstration.
    """
    M = np.vstack([np.asarray(cells[c], float) for c in cells])   # configurations × graines
    k, n = M.shape
    C = np.corrcoef(M)
    iu = np.triu_indices(k, 1)
    grand = M.mean()
    seed_eff = M.mean(axis=0) - grand
    cfg_eff = M.mean(axis=1) - grand
    resid = M - grand - seed_eff[None, :] - cfg_eff[:, None]
    f_seed = (k * (seed_eff ** 2).sum() / (n - 1)) / ((resid ** 2).sum() / ((k - 1) * (n - 1)))
    return {"mean_corr": float(C[iu].mean()), "min_corr": float(C[iu].min()),
            "max_corr": float(C[iu].max()), "F_seed": float(f_seed),
            "df": f"{n - 1}, {(k - 1) * (n - 1)}"}


# ----------------------------------------------------------------- noms lisibles
def config_label(d: int, du: int, p: int) -> str:
    parts = [n for n, on in zip(("Double", "Dueling", "PER"), (d, du, p)) if on]
    return "DQN de base" if not parts else " + ".join(parts)


# ----------------------------------------------------------------- figures
COLORS = {"base": "#7a7a7a", "series": "#257de0", "random": "#ec4647", "heur": "#008a17",
          "full": "#f47230", "text": "#191919", "muted": "#666666"}


def _style(ax):
    ax.grid(True, axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=COLORS["muted"], labelsize=8)


def mean_curve_ci(curves, rng, n_boot=2000):
    c = np.vstack(curves)
    idx = rng.integers(0, len(c), size=(n_boot, len(c)))
    boots = c[idx].mean(axis=1)
    return c.mean(axis=0), np.quantile(boots, 0.025, axis=0), np.quantile(boots, 0.975, axis=0)


def make_figures(runs, baselines, cells, final_rows, effects, variation, rng):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9})
    rand = baselines.get((MAIN_FPR, "random"))
    heur = baselines.get((MAIN_FPR, "restore_on_alert"))

    # Figure 1 : courbes moyennes, une petite vignette par configuration, DQN de base en gris dans chacune.
    main = [r for r in runs if r["fpr"] == MAIN_FPR]
    by_cfg = {}
    for r in main:
        by_cfg.setdefault((r["double"], r["dueling"], r["per"]), []).append(r)
    base_runs = by_cfg.get((0, 0, 0), [])
    fig, axes = plt.subplots(2, 4, figsize=(11, 5), sharex=True, sharey=True)
    for ax, cfg in zip(axes.flat, sorted(by_cfg, key=lambda c: (sum(c), [-x for x in c]))):
        _style(ax)
        steps = by_cfg[cfg][0]["steps"] / 1000
        if base_runs and cfg != (0, 0, 0):
            m, lo, hi = mean_curve_ci([r["curve"] for r in base_runs], rng)
            ax.plot(steps, m, color=COLORS["base"], linewidth=1.5, label="DQN de base")
        m, lo, hi = mean_curve_ci([r["curve"] for r in by_cfg[cfg]], rng)
        ax.fill_between(steps, lo, hi, color=COLORS["series"], alpha=0.2, linewidth=0)
        ax.plot(steps, m, color=COLORS["series"], linewidth=2, label="Configuration")
        if rand is not None:
            ax.axhline(rand.mean(), color=COLORS["random"], linestyle="--", linewidth=1)
        if heur is not None:
            ax.axhline(heur.mean(), color=COLORS["heur"], linestyle="--", linewidth=1)
        ax.set_title(f"{config_label(*cfg)} (n = {len(by_cfg[cfg])})", color=COLORS["text"])
    for ax in axes[-1]:
        ax.set_xlabel("Pas d'entraînement (milliers)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Retour d'évaluation")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=COLORS["series"], lw=2, label="Configuration (moyenne des graines)"),
               Patch(color=COLORS["series"], alpha=0.2, label="IC 95 % bootstrap sur les graines"),
               Line2D([], [], color=COLORS["base"], lw=1.5, label="DQN de base"),
               Line2D([], [], color=COLORS["random"], ls="--", lw=1, label="Aléatoire"),
               Line2D([], [], color=COLORS["heur"], ls="--", lw=1, label="Heuristique « restaurer si alerte »")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / "fig_learning_curves.png", dpi=200)
    plt.close(fig)

    # Figure 2 : performance finale par configuration (point + IC 95 %), triée.
    rows = sorted([r for r in final_rows if r["fpr"] == MAIN_FPR], key=lambda r: r["mean"])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    _style(ax)
    ax.grid(True, axis="x", color="#e6e6e6", linewidth=0.8)
    ax.grid(False, axis="y")
    y = np.arange(len(rows))
    ax.errorbar([r["mean"] for r in rows], y,
                xerr=[[r["mean"] - r["ci_low"] for r in rows], [r["ci_high"] - r["mean"] for r in rows]],
                fmt="o", color=COLORS["series"], ecolor=COLORS["series"], elinewidth=2, capsize=0, markersize=6)
    ax.set_yticks(y, [r["config"] for r in rows])
    if rand is not None:
        ax.axvline(rand.mean(), color=COLORS["random"], linestyle="--", linewidth=1)
        ax.text(rand.mean(), len(rows) - 0.4, " aléatoire", color=COLORS["muted"], fontsize=8, va="bottom")
    if heur is not None:
        ax.axvline(heur.mean(), color=COLORS["heur"], linestyle="--", linewidth=1)
        ax.text(heur.mean(), len(rows) - 0.4, " heuristique", color=COLORS["muted"], fontsize=8, va="bottom", ha="right")
    ax.set_xlabel("Retour final moyen (100 épisodes d'évaluation, moyenne sur les graines, IC 95 %)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_final_performance.png", dpi=200)
    plt.close(fig)

    # Figure 3 : effets du plan factoriel (forest plot).
    fig, ax = plt.subplots(figsize=(7, 3.2))
    _style(ax)
    ax.grid(True, axis="x", color="#e6e6e6", linewidth=0.8)
    ax.grid(False, axis="y")
    eff = list(reversed(effects))
    y = np.arange(len(eff))
    ax.axvline(0, color="#9c9c9c", linewidth=1)
    ax.errorbar([e["effect"] for e in eff], y,
                xerr=[[e["effect"] - e["ci_low"] for e in eff], [e["ci_high"] - e["effect"] for e in eff]],
                fmt="o", color=COLORS["series"], elinewidth=2, capsize=0, markersize=6)
    ax.set_yticks(y, [e["term"] for e in eff])
    ax.set_xlabel("Effet sur le retour final (IC 95 % bootstrap) ; > 0 = amélioration")
    fig.tight_layout()
    fig.savefig(FIG / "fig_effects.png", dpi=200)
    plt.close(fig)

    # Figure 4 : variation du taux de fausses alertes.
    if variation:
        fprs = sorted({v["fpr"] for v in variation})
        fig, ax = plt.subplots(figsize=(6, 3.6))
        _style(ax)
        series = [("DQN de base", COLORS["base"], "o", -0.004), ("Double + Dueling + PER", COLORS["full"], "s", 0.004),
                  ("Heuristique", COLORS["heur"], "^", 0.0), ("Aléatoire", COLORS["random"], "v", 0.0)]
        for name, color, marker, dx in series:
            pts = [v for v in variation if v["policy"] == name]
            pts.sort(key=lambda v: v["fpr"])
            if not pts:
                continue
            x = [v["fpr"] + dx for v in pts]
            ax.errorbar(x, [v["mean"] for v in pts],
                        yerr=[[v["mean"] - v["ci_low"] for v in pts], [v["ci_high"] - v["mean"] for v in pts]],
                        color=color, marker=marker, linewidth=2, elinewidth=1.5, capsize=0, markersize=6, label=name)
        ax.set_xticks(fprs, [f"{f:.2f}".replace(".", ",") for f in fprs])
        ax.set_xlabel("Taux de fausses alertes (FPR)")
        ax.set_ylabel("Retour final moyen (IC 95 %)")
        # Légende sous le graphique : à l'intérieur, elle masquait les points de gauche.
        ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
        fig.tight_layout()
        fig.savefig(FIG / "fig_variation_fpr.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


# ----------------------------------------------------------------- programme principal
def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fmt(x: float) -> str:
    return f"{x:.2f}".replace(".", ",").replace("-", "−")


def fmt_p(p: float) -> str:
    return "< 0,0001" if p < 1e-4 else f"{p:.4f}".replace(".", ",")


def main() -> None:
    rng = np.random.default_rng(RNG_SEED)
    # Générateur séparé pour l'analyse appariée : l'analyse principale reste identique au chiffre près.
    rng_paired = np.random.default_rng(RNG_SEED + 1)
    runs = load_runs()
    baselines = load_baselines()
    if not runs:
        raise SystemExit("Aucun résultat dans results/raw/.")

    # 1. Performance finale par configuration (et par FPR).
    groups: dict = {}
    for r in runs:
        groups.setdefault((r["fpr"], r["double"], r["dueling"], r["per"]), []).append(r)
    for key, rs in groups.items():      # rangés par graine : indispensable pour l'appariement
        finals_by_seed(rs)              # refuse deux fichiers pour la même configuration et la même graine
        rs.sort(key=lambda r: r["seed"])
    final_rows = []
    for (fpr, d, du, p), rs in sorted(groups.items()):
        finals = np.array([r["final"] for r in rs])
        aucs = np.array([r["auc"] for r in rs])
        lo, hi = bootstrap_ci(finals, rng)
        alo, ahi = bootstrap_ci(aucs, rng)
        final_rows.append({"fpr": fpr, "double": d, "dueling": du, "per": p, "config": config_label(d, du, p),
                           "n_seeds": len(rs), "mean": float(finals.mean()), "ci_low": lo, "ci_high": hi,
                           "std": float(finals.std(ddof=1)) if len(rs) > 1 else 0.0,
                           "median": float(np.median(finals)), "auc_mean": float(aucs.mean()),
                           "auc_ci_low": alo, "auc_ci_high": ahi})
    write_csv(OUT / "final_performance.csv", final_rows)

    # 2. Effets du plan factoriel 2^3 (FPR de référence, seulement si les 8 cellules existent).
    cells = {(d, du, p): np.array([r["final"] for r in groups[(MAIN_FPR, d, du, p)]])
             for d, du, p in itertools.product((0, 1), repeat=3) if (MAIN_FPR, d, du, p) in groups}
    effects = factorial_effects(cells, rng) if len(cells) == 8 else []
    diag = None
    if effects:
        # Appariement explicite : toutes les cellules indexées par les mêmes graines.
        paired_cells, _ = pair_cells_by_seed({c: groups[(MAIN_FPR, *c)] for c in cells})
        paired = factorial_effects_paired(paired_cells, rng_paired)
        for e in effects:
            e["ci_low_paired"], e["ci_high_paired"] = paired[e["term"]]
        diag = seed_effect_diagnostic(paired_cells)
    write_csv(OUT / "effects.csv", effects)
    if diag:
        write_csv(OUT / "seed_effect.csv", [diag])

    # 3. Comparaisons prévues : chaque amélioration seule et la combinaison complète contre DQN de base.
    planned = [((1, 0, 0), "Double seul"), ((0, 1, 0), "Dueling seul"), ((0, 0, 1), "PER seul"),
               ((1, 1, 1), "Double + Dueling + PER")]
    comps = []
    if (0, 0, 0) in cells:
        for cfg, name in planned:
            if cfg not in cells:
                continue
            a, b = cells[(0, 0, 0)], cells[cfg]
            boot = (b[rng.integers(0, len(b), (N_BOOT, len(b)))].mean(1)
                    - a[rng.integers(0, len(a), (N_BOOT, len(a)))].mean(1))
            pa, pb, pseeds = pair_by_seed(groups[(MAIN_FPR, 0, 0, 0)], groups[(MAIN_FPR, *cfg)])
            plo, phi = paired_bootstrap_diff(pa, pb, rng_paired)
            comps.append({"comparison": f"{name} − DQN de base", "diff": float(b.mean() - a.mean()),
                          "ci_low": float(np.quantile(boot, 0.025)), "ci_high": float(np.quantile(boot, 0.975)),
                          "p_perm": permutation_test(a, b, rng),
                          "n_paired": len(pseeds), "ci_low_paired": plo, "ci_high_paired": phi,
                          "p_signflip": sign_flip_test(pa, pb)})
        for c, adj in zip(comps, holm([c["p_perm"] for c in comps])):
            c["p_holm"] = adj
        for c, adj in zip(comps, holm([c["p_signflip"] for c in comps])):
            c["p_signflip_holm"] = adj
    write_csv(OUT / "comparisons.csv", comps)

    # 4. Variation du taux de fausses alertes.
    variation = []
    for fpr in sorted({r["fpr"] for r in runs}):
        for (cfg, name) in [((0, 0, 0), "DQN de base"), ((1, 1, 1), "Double + Dueling + PER")]:
            if (fpr, *cfg) in groups:
                x = np.array([r["final"] for r in groups[(fpr, *cfg)]])
                lo, hi = bootstrap_ci(x, rng)
                variation.append({"fpr": fpr, "policy": name, "n": len(x), "mean": float(x.mean()),
                                  "ci_low": lo, "ci_high": hi})
        for key, name in [("restore_on_alert", "Heuristique"), ("random", "Aléatoire")]:
            if (fpr, key) in baselines:
                x = baselines[(fpr, key)]
                lo, hi = bootstrap_ci(x, rng)
                variation.append({"fpr": fpr, "policy": name, "n": len(x), "mean": float(x.mean()),
                                  "ci_low": lo, "ci_high": hi})
    write_csv(OUT / "variation.csv", variation)

    # 4b. Écart « combinaison complète − DQN de base » à chaque niveau de FPR (annoncé dans le protocole).
    var_diff = []
    for fpr in sorted({r["fpr"] for r in runs}):
        if (fpr, 0, 0, 0) in groups and (fpr, 1, 1, 1) in groups:
            a = np.array([r["final"] for r in groups[(fpr, 0, 0, 0)]])
            b = np.array([r["final"] for r in groups[(fpr, 1, 1, 1)]])
            boot = (b[rng.integers(0, len(b), (N_BOOT, len(b)))].mean(1)
                    - a[rng.integers(0, len(a), (N_BOOT, len(a)))].mean(1))
            pa, pb, pseeds = pair_by_seed(groups[(fpr, 0, 0, 0)], groups[(fpr, 1, 1, 1)])
            plo, phi = paired_bootstrap_diff(pa, pb, rng_paired)
            var_diff.append({"fpr": fpr, "diff_full_minus_base": float(b.mean() - a.mean()),
                             "ci_low": float(np.quantile(boot, 0.025)), "ci_high": float(np.quantile(boot, 0.975)),
                             "p_perm": permutation_test(a, b, rng),
                             "n_paired": len(pseeds), "ci_low_paired": plo, "ci_high_paired": phi,
                             "p_signflip": sign_flip_test(pa, pb)})
    for v, adj in zip(var_diff, holm([v["p_perm"] for v in var_diff])):
        v["p_holm"] = adj
    for v, adj in zip(var_diff, holm([v["p_signflip"] for v in var_diff])):
        v["p_signflip_holm"] = adj
    write_csv(OUT / "variation_diff.csv", var_diff)

    make_figures(runs, baselines, cells, final_rows, effects, variation, rng)

    # 5. Résumé lisible.
    lines = ["# Résumé de l'analyse", "",
             f"{len(runs)} entraînements lus. IC 95 % par bootstrap ({N_BOOT} tirages, graines = unité).", "",
             "## Performance finale (FPR 0,10)", "",
             "| Configuration | n | Moyenne | IC 95 % | Aire sous la courbe |", "| --- | --- | --- | --- | --- |"]
    for r in sorted([r for r in final_rows if r["fpr"] == MAIN_FPR], key=lambda r: -r["mean"]):
        lines.append(f"| {r['config']} | {r['n_seeds']} | {fmt(r['mean'])} | [{fmt(r['ci_low'])} ; {fmt(r['ci_high'])}] "
                     f"| {fmt(r['auc_mean'])} |")
    for key, name in [("random", "Aléatoire"), ("restore_on_alert", "Heuristique")]:
        if (MAIN_FPR, key) in baselines:
            x = baselines[(MAIN_FPR, key)]
            lines.append(f"| {name} (100 épisodes) | — | {fmt(x.mean())} | — | — |")
    if effects:
        lines += ["", "## Effets du plan 2³", "", "| Terme | Effet | IC 95 % |", "| --- | --- | --- |"]
        lines += [f"| {e['term']} | {fmt(e['effect'])} | [{fmt(e['ci_low'])} ; {fmt(e['ci_high'])}] |" for e in effects]
    if comps:
        lines += ["", "## Comparaisons prévues (permutation, correction de Holm)", "",
                  "| Comparaison | Différence | IC 95 % | p | p (Holm) |", "| --- | --- | --- | --- | --- |"]
        lines += [f"| {c['comparison']} | {fmt(c['diff'])} | [{fmt(c['ci_low'])} ; {fmt(c['ci_high'])}] "
                  f"| {fmt_p(c['p_perm'])} | {fmt_p(c['p_holm'])} |" for c in comps]
    if variation:
        lines += ["", "## Variation du taux de fausses alertes", "",
                  "| FPR | Politique | n | Moyenne | IC 95 % |", "| --- | --- | --- | --- | --- |"]
        lines += [f"| {fmt(v['fpr'])} | {v['policy']} | {v['n']} | {fmt(v['mean'])} | [{fmt(v['ci_low'])} ; {fmt(v['ci_high'])}] |"
                  for v in variation]
    if var_diff:
        lines += ["", "## Écart combinaison complète − DQN de base selon le FPR (permutation, Holm)", "",
                  "| FPR | Écart | IC 95 % | p | p (Holm) |", "| --- | --- | --- | --- | --- |"]
        lines += [f"| {fmt(v['fpr'])} | {fmt(v['diff_full_minus_base'])} | [{fmt(v['ci_low'])} ; {fmt(v['ci_high'])}] "
                  f"| {fmt_p(v['p_perm'])} | {fmt_p(v['p_holm'])} |" for v in var_diff]
    lines += ["", "## Analyse de sensibilité appariée par graine", ""]
    if diag:
        lines += [f"Effet graine : corrélation moyenne entre configurations {fmt(diag['mean_corr'])} "
                  f"(min {fmt(diag['min_corr'])}, max {fmt(diag['max_corr'])}) ; "
                  f"F(graine) = {fmt(diag['F_seed'])} (ddl {diag['df']}). Aucun effet graine détectable "
                  f"avec ces graines ; cela ne prouve pas son absence.", ""]
    if effects and "ci_low_paired" in effects[0]:
        lines += ["| Terme | Effet | IC 95 % apparié |", "| --- | --- | --- |"]
        lines += [f"| {e['term']} | {fmt(e['effect'])} | [{fmt(e['ci_low_paired'])} ; {fmt(e['ci_high_paired'])}] |"
                  for e in effects]
        lines.append("")
    if comps:
        lines += ["| Comparaison | Différence | IC 95 % apparié | p (inversion de signe) | p (Holm) |",
                  "| --- | --- | --- | --- | --- |"]
        lines += [f"| {c['comparison']} | {fmt(c['diff'])} | [{fmt(c['ci_low_paired'])} ; {fmt(c['ci_high_paired'])}] "
                  f"| {fmt_p(c['p_signflip'])} | {fmt_p(c['p_signflip_holm'])} |" for c in comps]
        lines.append("")
    if var_diff:
        lines += ["| FPR | Écart complet − base | IC 95 % apparié | p (inversion de signe) | p (Holm) |",
                  "| --- | --- | --- | --- | --- |"]
        lines += [f"| {fmt(v['fpr'])} | {fmt(v['diff_full_minus_base'])} | [{fmt(v['ci_low_paired'])} ; {fmt(v['ci_high_paired'])}] "
                  f"| {fmt_p(v['p_signflip'])} | {fmt_p(v['p_signflip_holm'])} |" for v in var_diff]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nTableaux : {OUT}\nFigures  : {FIG}")


if __name__ == "__main__":
    main()
