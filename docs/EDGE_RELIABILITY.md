# FIABILITÉ DES EDGES — diagnostic et plan de correction (J38→J39)

> Suite directe de `docs/MATH_RIGOR.md`. À J35, le bootstrap a révélé que
> 18 des 19 assertions du rapport réel Djokovic vs Federer (400 matchs),
> pourtant toutes au-dessus du plancher `n≥30`, avaient un IC bootstrap sur
> `edge` contenant 0 (cf. `docs/ADR.md`, ADR-005 §3). Ce document explique
> POURQUOI, quantitativement, puis planifie la correction.

---

## 1. Pourquoi si peu d'edges sont significatifs — diagnostic quantifié

**`edge` n'est pas une proportion, c'est une différence de 4 proportions.**

```
edge = (D_joueur(c,dir) − D̄_joueur(c)) − (D_pop(c,dir) − D̄_pop(c))
     =  win           −  base          −  pop_win        +  pop_base
```

Quatre termes, chacun estimé sur un échantillon fini, chacun porteur de sa
propre incertitude. Si on suppose ces quatre erreurs à peu près indépendantes
(approximation raisonnable : `win`/`base` viennent du joueur, `pop_win`/
`pop_base` de la population, échantillons disjoints), la règle d'addition des
variances donne :

```
Var(edge) ≈ Var(win) + Var(base) + Var(pop_win) + Var(pop_base)
```

Quatre variances qui s'additionnent → l'écart-type de `edge` est mécaniquement
plus grand que celui de chacun de ses termes pris isolément (facteur ~2 dans
le pire cas où les 4 échantillons sont de taille comparable). Or ADR-005 §3
a déjà chiffré la demi-largeur de l'IC Wilson d'**une seule** proportion à
`n=30` : jusqu'à **±14.4 points**. En combinant 4 termes de cet ordre, l'IC de
`edge` peut mécaniquement atteindre ±25 à ±30 points — largement de quoi
avaler un edge de +8 points comme celui affiché dans l'exemple qui a motivé
tout ce travail.

**Conclusion du diagnostic.** Ce n'est pas un bug ponctuel ni une erreur de
calcul : c'est une conséquence arithmétique inévitable de la définition de
`edge` telle qu'elle existe (différence-de-différences, ADR construite pour
de bonnes raisons — nettoyer le biais de population, cf. jalon J16). Le
problème n'est donc pas "corriger un calcul", mais choisir comment RÉDUIRE la
variance de `edge` (§2 ci-dessous) et comment la COMMUNIQUER honnêtement en
attendant (§3).

**Effet secondaire à noter, pas à corriger dans l'immédiat.** Le rapport
affiche potentiellement une dizaine d'assertions simultanément : tester autant
d'hypothèses en parallèle sans correction (type Benjamini-Hochberg, contrôle
du taux de fausses découvertes) augmente encore le risque qu'une assertion
"significative" le soit par hasard. Ce n'est pas ce qui explique le 18/19
observé (le problème dominant est la variance individuelle de `edge`, pas les
comparaisons multiples), mais ça vaut la peine d'être gardé en tête si, après
J39, plusieurs edges redeviennent significatifs simultanément.

---

## 2. J39 — Réduire la variance de `edge` par shrinkage (avant/en plus du bootstrap)

**Principe.** Le shrinkage empirique (déjà utilisé pour `V(a|s)`, J37, Efron &
Morris 1975) s'applique tout aussi bien à `edge` : au lieu de calculer chaque
cellule (contexte, direction) de façon totalement indépendante puis de
bootstrapper son incertitude a posteriori, on peut d'abord régulariser
`win`/`base` vers une moyenne partagée entre cellules voisines (même
`skill_type`, contextes de pression comparables), ce qui réduit
mécaniquement `Var(win)` et `Var(base)` — donc `Var(edge)` — avant même de
calculer l'IC.

**Ce qui change concrètement.** `win`/`base` (et leurs équivalents
population) passeraient par le même `ActionValueModel` shrinké déjà utilisé
pour `V(a|s)`, plutôt que par un simple ratio empirique `k/n` par cellule.
C'est une réutilisation directe de l'infrastructure J37 (`alpha`, `beta`
déjà calibrés), pas un nouvel estimateur à concevoir de zéro.

**Compromis à documenter.** Le shrinkage réduit la variance mais introduit un
biais (on tire chaque cellule vers une moyenne partagée). Il faut vérifier,
sur le même jeu de test que J35 (Djokovic vs Federer), que le nombre
d'assertions significatives augmente SANS que les edges affichés deviennent
artificiellement plats/indiscernables les uns des autres — sinon le rapport
devient statistiquement défendable mais tactiquement vide, ce qui ne sert à
rien pour le pro.

**Fichiers concernés** : `src/models/action_value.py` (réutiliser
`ActionValueModel` pour `win`/`base`/`pop_win`/`pop_base`), `src/matchup/engine.py`
(`_confront_axis`, `bootstrap_edge_ci` doit bootstrapper sur les valeurs
shrinkées, pas sur les ratios bruts).

**Critère de succès** : sur le rapport Djokovic vs Federer, le nombre
d'edges avec IC bootstrap excluant 0 augmente strictement par rapport à
l'état J35 (actuellement 1/19) ; test de non-régression vérifiant que
`edge_significant=True` implique toujours `edge` non nul et de signe cohérent
avec `win > base`.

**Source** : Efron, B. & Morris, C. (1975). *Data analysis using Stein's
estimator and its generalizations*. JASA, 70(350), 311–319. (même référence
que J37 — extension naturelle du shrinkage déjà validé, pas une nouvelle
méthode.)

**Réalisé (J39, 2026-07-03).** `ActionValueModel.fit_cells` (shrinkage depuis
cellules agrégées) + `bootstrap_edge_ci(..., shrink=...)` (shrinkage ré-appliqué
à chaque tirage). Djokovic vs Federer, 400 matchs, mêmes conditions que J35 :
edges significatifs **1 → 2** (critère « augmente strictement » ✅), sans
aplatissement des écarts tactiques. Nuance découverte à l'implémentation : le
shrinkage réduit bien `Var(win)` mais tire AUSSI le point `edge` vers 0
(l'écart `win − base` rétrécit du facteur `n/(n+α)`) — le gain net de
significativité vient donc surtout de la réduction de variance sur la population
et les termes secondaires, pas d'un simple resserrement à point fixe. Effet de
bord assumé : le dé-biais structurel (soustraction exacte à J16) devient
approximatif (résidu ±1-2 pts des deux signes, cellule joueur tirée plus fort
que la population) — petit et non significatif, donc neutralisé par le
garde-fou de significativité (J35). Détail chiffré : ADR-007 §1, `JOURNAL.md`
J39.

**Raffiné (J40, 2026-07-03) — ancrage joueur→population.** L'effet de bord
ci-dessus (résidu structurel) est supprimé en changeant la CIBLE du shrinkage :
au lieu de tirer le joueur vers ses propres moyennes (mode "self"), on l'ancre
vers la POPULATION (mode "pop", nouveau défaut) — `win`→`pop_win`, `base`→
`pop_base` — et on fige la population comme référence non ré-échantillonnée. Un
motif purement structurel (joueur = population) redonne `edge = 0` EXACTEMENT,
tirage par tirage : la garantie algébrique de J16 est restaurée sans perdre la
réduction de variance. Sur données réelles (Djokovic vs Federer, self vs pop
côte à côte), le nombre d'edges significatifs est INCHANGÉ (sur vraies cellules
`n≫α`, self≈pop) et il n'y a pas d'aplatissement ; le gain est de correction/
interprétabilité, pas de signal supplémentaire. Compromis : l'IC ignore
formellement la variance d'échantillonnage de la population (négligeable, taille
10-50× la cellule joueur). Détail : ADR-007 §1, `JOURNAL.md` J40.

---

## 3. J38 — Refondre l'affichage du rapport autour de la significativité

**Constat.** Le rapport actuel affiche toutes les assertions `n≥30`, avec une
simple annotation `[avantage NON SIGNIFICATIF...]` sur celles qui échouent au
bootstrap. En pratique (18/19 cas), c'est presque tout le rapport qui porte
cette annotation — noyée dans le flux, elle perd son effet d'alerte et le
rapport reste lisible comme une liste d'"avantages" alors que la plupart n'en
sont pas.

**Recommandation.** Réorganiser la sortie de `report.py` en deux temps :

1. **Section "Constats robustes"** — uniquement les assertions avec
   `edge_significant=True`. C'est la section que le pro doit lire en premier
   et sur laquelle bâtir la stratégie de match.
2. **Section "Tendances à confirmer"** — les assertions `n≥30` mais non
   significatives, regroupées et explicitement présentées comme "direction
   observée sur l'historique, à confirmer par plus de données ou l'oeil du
   coach" plutôt que noyées phrase par phrase dans le corps du rapport.

**Ne pas faire disparaître les tendances non significatives** : elles restent
une information (une direction observée, même incertaine, vaut mieux que rien
pour un coach qui va de toute façon croiser ça avec son propre œil). Le but
est de ne plus les présenter au même niveau de certitude que les constats
robustes.

**Fichiers concernés** : `src/matchup/report.py` (restructuration des Blocs
2/3 en deux sous-sections), `tests/test_report.py` (vérifier que les deux
sections existent et sont correctement peuplées sur un cas réel/synthétique).

**Critère de succès** : sur le rapport Djokovic vs Federer courant, la
section "Constats robustes" contient exactement les assertions
`edge_significant=True` (avant J39, donc potentiellement 1 seule — c'est
attendu et doit rester visible tel quel, pas masqué) ; relecture à blanc du
rapport confirmant qu'on comprend immédiatement, en tête de document, sur
combien de constats on peut s'appuyer avec confiance.

**Ordre recommandé** : faire **J38 avant J39** si tu veux voir l'ampleur du
problème clairement affichée avant de la corriger (utile pour la review avec
le pro : montrer qu'on est conscient du problème). Faire **J39 avant J38** si
tu préfères ne montrer le rapport restructuré qu'une fois qu'il contient déjà
plus de constats robustes. Les deux ordres sont défendables ; aucune
dépendance technique entre les deux jalons.

---

## 4. Conséquence sur le plan J25→J31 (vocabulaire coach)

Le plan de câblage du vocabulaire coach (directions Wardlaw, buckets de
longueur d'échange, patterns nommés, split défense fond/filet) **reste
valide sur le fond**, mais chacun de ces jalons **subdivise encore les
cellules existantes** — donc réduit encore `n` par cellule, donc aggrave
mécaniquement le problème diagnostiqué en §1 s'il est fait avant J38/J39.

**Recommandation** : traiter J38/J39 en premier. Une fois `edge` shrinké et le
rapport honnête sur ce qui est robuste, reprendre J25-J31 avec un test
systématique : pour chaque nouvelle subdivision introduite, vérifier son
effet sur le nombre d'assertions significatives (même protocole que le
critère de succès J39) plutôt que de l'ajouter en confiance aveugle.

---

## Références consolidées

- Efron, B. & Morris, C. (1975). *Data analysis using Stein's estimator and
  its generalizations*. JASA, 70(350), 311–319.
- Composition de variance de sommes/différences de variables indépendantes :
  résultat standard (loi de propagation des incertitudes), déjà implicite
  dans l'usage du bootstrap depuis J35.
- Benjamini, Y. & Hochberg, Y. (1995). *Controlling the False Discovery Rate:
  A Practical and Powerful Approach to Multiple Testing*. Journal of the
  Royal Statistical Society B, 57(1), 289–300. (mentionné en §1, à garder en
  réserve si besoin après J39.)
