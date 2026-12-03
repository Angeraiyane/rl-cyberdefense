# Journal des contributions

Une ligne par personne et par jour de travail : date, ce qui a été fait, numéros des PR. L'historique Git sert de preuve.

| Date | Membre | Contribution | PR |
| --- | --- | --- | --- |
| 2026-11-17 | Ange | Plan de travail, note de cadrage, environnement `CyberDefenseEnv`, politiques de référence, réseaux (MLP, Dueling), rejeu (uniforme, PER), tests, infrastructure du dépôt (CODEOWNERS, protection de `main`, tests automatiques) | — |
| 2026-11-17 | Babacar | Agent DQN et Double DQN, boucle d'entraînement et d'évaluation, gestion des graines, tests (dont fin réelle / troncature et Double DQN), figure DQN vs références, script `make_figures.py` | #1 |
| 2026-11-17 | Ange | Relecture de la PR #1 (2 demandes de modifications), fusion ; rendu de la semaine 1 (note de cadrage, rendu semaine 1, étiquette `semaine-1`) | #1 |
| 2026-11-29 | Ange | Gel du protocole ; script de campagne reprenable `run_campaign.py` + tests ; exécution des 120 entraînements ; script d'analyse statistique `analyze.py` + tests ; figures ; rapport LaTeX | #2 |
| 2026-11-30 | Babacar | Relecture de la PR #2 (1ʳᵉ et 2ᵉ revues) : proposition d'une analyse appariée par graine et réanalyse indépendante des résultats ; identité des graines avant chaque comparaison, nuance du diagnostic, traçabilité de la note de cadrage | #2 |
| 2026-11-30 | Ange | Analyse de sensibilité appariée (bootstrap apparié, inversion de signe, diagnostic de l'effet graine) + tests ; mise à jour du rapport | #2 |
| Entre le 30/11 et le 03/12 | Babacar | Relecture de la PR #2 (3ᵉ revue) : détection des graines en double dans `pair_cells_by_seed()` | #2 |
| 2026-12-03 | Ange | Association explicite par graine dans toutes les comparaisons appariées, détection des doublons, note de cadrage dans `docs/`, tests (80 au total) | #2 |
| 2026-12-03 | Babacar | Relecture de la PR #2 (4ᵉ revue) : exécution des 80 tests ; robustesse de `run_campaign.py` (écriture des références, gestion des échecs, validation des CSV) | #2 |
| 2026-12-03 | Ange | `run_campaign.py` : références écrites de façon atomique et validées, échecs comptés avec code de sortie non nul, validation stricte des CSV ; 16 tests ajoutés (96 au total) | #2 |
| 2026-12-03 | Babacar | Relecture de la PR #2 (5ᵉ revue) : vérification indépendante (96 tests, 120 résultats et références validés) ; pas décimaux dans `is_complete()` | #2 |
| 2026-12-03 | Ange | `is_complete()` : refus des pas non entiers ; 2 tests ajoutés (98 au total) | #2 |

Usage de l'IA : un assistant d'IA (Claude, Anthropic) a été utilisé pour la planification, l'écriture et la revue de code, l'explication des concepts et l'aide à la rédaction. C'est déclaré dans le rapport.
