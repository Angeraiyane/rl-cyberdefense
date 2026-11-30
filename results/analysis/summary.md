# Résumé de l'analyse

120 entraînements lus. IC 95 % par bootstrap (10000 tirages, graines = unité).

## Performance finale (FPR 0,10)

| Configuration | n | Moyenne | IC 95 % | Aire sous la courbe |
| --- | --- | --- | --- | --- |
| Dueling | 10 | −13,99 | [−16,53 ; −11,71] | −27,09 |
| Double + Dueling | 10 | −14,49 | [−16,04 ; −13,00] | −23,74 |
| Double | 10 | −15,39 | [−17,47 ; −13,38] | −27,37 |
| Double + Dueling + PER | 10 | −18,84 | [−21,59 ; −16,01] | −39,31 |
| DQN de base | 10 | −20,22 | [−24,35 ; −16,24] | −36,43 |
| Dueling + PER | 10 | −23,03 | [−26,37 ; −20,14] | −49,77 |
| Double + PER | 10 | −44,67 | [−56,12 ; −32,80] | −60,47 |
| PER | 10 | −51,07 | [−58,06 ; −43,24] | −65,27 |
| Aléatoire (100 épisodes) | — | −43,28 | — | — |
| Heuristique (100 épisodes) | — | −7,05 | — | — |

## Effets du plan 2³

| Terme | Effet | IC 95 % |
| --- | --- | --- |
| Double | 3,73 | [−0,16 ; 7,71] |
| Dueling | 15,25 | [11,39 ; 19,01] |
| PER | −18,38 | [−22,13 ; −14,55] |
| Double × Dueling | −1,89 | [−5,83 ; 1,99] |
| Double × PER | 1,56 | [−2,19 ; 5,45] |
| Dueling × PER | 11,69 | [7,83 ; 15,46] |
| Double × Dueling × PER | 0,78 | [−3,04 ; 4,52] |

## Comparaisons prévues (permutation, correction de Holm)

| Comparaison | Différence | IC 95 % | p | p (Holm) |
| --- | --- | --- | --- | --- |
| Double seul − DQN de base | 4,83 | [0,39 ; 9,44] | 0,0625 | 0,1250 |
| Dueling seul − DQN de base | 6,23 | [1,57 ; 11,00] | 0,0240 | 0,0721 |
| PER seul − DQN de base | −30,85 | [−38,96 ; −22,21] | < 0,0001 | 0,0004 |
| Double + Dueling + PER − DQN de base | 1,38 | [−3,42 ; 6,46] | 0,6096 | 0,6096 |

## Variation du taux de fausses alertes

| FPR | Politique | n | Moyenne | IC 95 % |
| --- | --- | --- | --- | --- |
| 0,02 | DQN de base | 10 | −18,98 | [−27,70 ; −12,34] |
| 0,02 | Double + Dueling + PER | 10 | −13,54 | [−18,58 ; −9,48] |
| 0,02 | Heuristique | 100 | −2,29 | [−2,42 ; −2,17] |
| 0,02 | Aléatoire | 100 | −43,28 | [−48,28 ; −38,33] |
| 0,10 | DQN de base | 10 | −20,22 | [−24,36 ; −16,27] |
| 0,10 | Double + Dueling + PER | 10 | −18,84 | [−21,46 ; −15,93] |
| 0,10 | Heuristique | 100 | −7,05 | [−7,29 ; −6,85] |
| 0,10 | Aléatoire | 100 | −43,28 | [−48,33 ; −38,33] |
| 0,25 | DQN de base | 10 | −32,90 | [−35,65 ; −29,73] |
| 0,25 | Double + Dueling + PER | 10 | −40,62 | [−45,21 ; −37,13] |
| 0,25 | Heuristique | 100 | −11,58 | [−13,18 ; −10,56] |
| 0,25 | Aléatoire | 100 | −43,28 | [−48,36 ; −38,24] |

## Écart combinaison complète − DQN de base selon le FPR (permutation, Holm)

| FPR | Écart | IC 95 % | p | p (Holm) |
| --- | --- | --- | --- | --- |
| 0,02 | 5,44 | [−3,04 ; 15,06] | 0,2723 | 0,5446 |
| 0,10 | 1,38 | [−3,42 ; 6,38] | 0,6035 | 0,6035 |
| 0,25 | −7,72 | [−13,11 ; −3,02] | 0,0037 | 0,0111 |
