# RIGUEUR MATHÉMATIQUE — diagnostics, dérivations, sourcing statistique

> Contrairement à `docs/COACHING_VOCABULARY.md` (vocabulaire tennistique), ce
> document s'adresse à la validité STATISTIQUE interne du modèle : les
> constantes choisies à la main, les affirmations jamais testées, les
> identités jamais démontrées. Objectif : qu'un relecteur avec un bagage
> quantitatif (data scientist, statisticien du sport, ou le pro lui-même s'il
> est sensible aux chiffres) trouve une justification à chaque choix, pas
> seulement un résultat qui "a l'air de marcher".

---

## 1. Shrinkage `alpha=20, beta=50` — de choix arbitraire à estimateur empirique

**Constat.** `ActionValueModel` régularise chaque cellule (contexte, action)
vers la moyenne de son contexte (force `alpha`), puis chaque contexte vers la
moyenne globale (force `beta`). Les valeurs `alpha=20, beta=50` sont fixées en
dur dans le constructeur, sans justification autre qu'empirique informelle.

**Ce que dit la théorie.** C'est très exactement le problème résolu par
l'estimateur de James-Stein / Bayes empirique : Efron & Morris montrent que la
force de rétrécissement optimale se DÉRIVE des données — un rapport entre la
variance intra-cellule (bruit d'échantillonnage) et la variance inter-cellules
(signal réel entre contextes/actions). Fixer `alpha`/`beta` à la main revient à
deviner ce rapport plutôt que de l'estimer.

Réf. : Efron, B. & Morris, C. (1975). *Data analysis using Stein's estimator
and its generalizations*. Journal of the American Statistical Association,
70(350), 311–319.

**Recommandation concrète.**
- Option A (rigoureuse) : estimer `alpha`/`beta` par la formule empirique de
  Bayes (rapport variance intra/inter, par contexte), recalculé à chaque
  fit plutôt que codé en dur.
- Option B (pragmatique, moins de risque de régression) : grid-search de
  `alpha`/`beta` par validation croisée (le pipeline anti-fuite existe déjà,
  `cross_val_values`), en minimisant l'erreur de calibration hors-échantillon
  (voir §4) plutôt que la corrélation seule.
- Dans les deux cas : documenter la valeur retenue et POURQUOI, pas seulement
  "on a testé et ça marche".

---

## 2. Intervalles de confiance sur les `edge` — de l'affirmation au test

**Constat.** Le rapport affiche des `edge` en points de pourcentage
("+8.1 pts") sans jamais indiquer si cet écart est distinguable du bruit
d'échantillonnage. Le seul garde-fou actuel est le seuil binaire `n≥30`
(ADR-005), qui ne dit rien de la largeur de l'incertitude réelle.

**Ce que dit la théorie.** Pour une proportion (un `win_rate`) estimée sur un
échantillon de taille `n`, l'intervalle de confiance de Wilson est la
référence standard — plus fiable que l'approximation normale classique
lorsque `n` est petit ou la proportion proche de 0 ou 1 (exactement le régime
dans lequel `ten` opère : des cellules de 30 à quelques centaines de points).

Réf. : Wilson, E.B. (1927). *Probable inference, the law of succession, and
statistical inference*. Journal of the American Statistical Association,
22(158), 209–212.

Pour un `edge` (différence de deux proportions, elle-même déjà nette du biais
de population), un test de significativité adapté est le bootstrap : ré-
échantillonner les points avec remise, recalculer l'edge à chaque tirage, et
regarder si l'intervalle obtenu exclut 0.

Réf. : Efron, B. (1979). *Bootstrap methods: Another look at the jackknife*.
The Annals of Statistics, 7(1), 1–26.

**Recommandation concrète.** Calculer et afficher un IC de Wilson à côté de
chaque `win_rate`/`value_win_rate`, et un IC bootstrap (percentile, ~500-1000
tirages) à côté de chaque `edge`. Le plancher `n≥30` reste un garde-fou minimal
mais n'est plus la seule information de fiabilité donnée au lecteur.

---

## 3. Seuil `n≥30` (et `DEFAULT_FLOOR`) — d'un chiffre rond à une marge d'erreur ciblée

**Constat.** `ADR-005` fixe `n≥30` comme plancher d'affichage, dans `sequences.py`
et `engine.py`, "à calibrer empiriquement" — jamais fait.

**Ce que dit la théorie.** Le choix d'une taille d'échantillon minimale se
dérive normalement d'une marge d'erreur cible et d'un niveau de confiance
souhaité (analyse de puissance / précision), pas d'un nombre rond choisi par
convention. Pour une proportion, la largeur de l'IC de Wilson (§2) à `n` fixé
est calculable analytiquement : on peut choisir le `n` minimal qui garantit,
par exemple, une largeur d'IC inférieure à ±15 points à 90% de confiance,
plutôt que de fixer `n` d'abord et découvrir la largeur ensuite.

Réf. : Cohen, J. (1988). *Statistical Power Analysis for the Behavioral
Sciences* (2nd ed.). Erlbaum. — référence standard pour la détermination de
taille d'échantillon à partir d'une précision/puissance cible.

**Recommandation concrète.** Documenter le plancher comme une CONSÉQUENCE
d'une marge d'erreur choisie (ex. "n≥30 garantit un IC Wilson d'au plus
±X points à 90% de confiance dans le régime de win_rate observé chez nous"),
et non plus comme un chiffre isolé. Si la marge réelle à n=30 est trop large
pour être utile, ça doit se voir ici et motiver un relèvement du plancher —
pas être découvert plus tard par un pro sceptique.

---

## 4. Calibration de `V(a|s)` — au-delà de la corrélation OOS

**Constat.** La validation actuelle de `ActionValueModel` s'arrête à une
corrélation hors-échantillon (0.22 à J8, 0.062 après enrichissement du
contexte à J19). Une corrélation modeste ne dit pas si le modèle est bien
CALIBRÉ (quand il prédit 60%, le joueur gagne-t-il vraiment ~60% du temps ?)
— un modèle peut être mal corrélé mais bien calibré, ou l'inverse, et c'est la
calibration qui compte pour interpréter un `edge` en points de probabilité.

**Ce que dit la théorie.** Le score de Brier (moyenne des erreurs quadratiques
entre probabilité prédite et issue réalisée) et le diagramme de fiabilité
(reliability diagram : regrouper les prédictions par tranche, comparer la
moyenne prédite à la fréquence observée dans chaque tranche) sont les deux
diagnostics standards en évaluation de prévisions probabilistes, utilisés
aussi bien en météorologie qu'en sport.

Réf. : Brier, G.W. (1950). *Verification of forecasts expressed in terms of
probability*. Monthly Weather Review, 78(1), 1–3.

**Recommandation concrète.** Ajouter, en plus de la corrélation OOS déjà
calculée, (a) un score de Brier global du modèle `V(a|s)`, et (b) un
diagramme de fiabilité (même en version texte/tableau : par décile de
probabilité prédite, comparer prédiction moyenne vs taux de victoire réel).
Si la calibration est mauvaise dans certaines tranches (ex. le modèle
surestime les probabilités extrêmes), il faut le savoir avant de présenter des
`edge` au pro comme des points de probabilité fiables.

---

## 5. L'identité de décomposition `SQ_t = VACC_t − Shot_IQ_cost_t` — de la vérification numérique à la preuve

**Constat.** L'identité est vérifiée numériquement à 5.5e-17 (erreur
d'arrondi flottant), mais jamais démontrée algébriquement dans la
documentation — seul le commentaire de code l'esquisse.

**Ce que ça demande.** Une preuve à trois lignes suffit, à partir des
définitions déjà posées :
```
SQ_t          = y − V_best(s)            (déf. : issue vs meilleure décision)
VACC_t        = y − V_chosen(s)          (déf. : résidu d'exécution)
Shot_IQ_cost_t = V_best(s) − V_chosen(s)  (déf. : coût décisionnel, ≥ 0)

VACC_t − Shot_IQ_cost_t = (y − V_chosen(s)) − (V_best(s) − V_chosen(s))
                        = y − V_best(s)
                        = SQ_t   ∎
```
**Recommandation concrète.** Ajouter cette preuve telle quelle (ou une version
formatée) dans `docs/SCIENCE.md`, à côté de la définition de la décomposition.
Ce n'est pas un travail de recherche — c'est de la transparence : montrer que
l'identité est structurellement garantie, pas un heureux hasard numérique.

---

## 6. Plan d'implémentation — Phase 5 « rigueur statistique » (J33→J37)

> J32 (I(s) branché) est en cours d'exécution séparée. Ces jalons sont
> indépendants et peuvent démarrer en parallèle ou juste après. Aucun n'ajoute
> de fonctionnalité utilisateur : ils rendent auditable ce qui existe déjà.

### J33 — Diagnostics de calibration de V(a|s) (Brier + reliability) ✅
**Fichiers** : `src/models/action_value.py` (nouvelles fonctions
`brier_score(model, events)`, `reliability_table(model, events, n_bins=10)`),
`tests/test_action_value.py`.
**Action** : calculer Brier score et table de fiabilité sur le même schéma
anti-fuite que `cross_val_values` (pas de nouveau risque de fuite). Documenter
le résultat dans `docs/JOURNAL.md`.
**Source** : Brier (1950), §4. **Critère de succès** : Brier score calculé sur
données réelles + table de fiabilité à 10 tranches, avec au moins un
commentaire sur les tranches mal calibrées si elles existent.
**Résultat** (400 matchs réels, `n_folds=5`) : service Brier=0.220 (baseline
constante 0.25), échange enrichi Brier=0.249 (quasi baseline, cohérent avec la
faible corrélation 0.062 de J19 — peu de signal directionnel une fois le
contexte enrichi appliqué). Les deux modèles sont **bien calibrés** : écart
`|gap|` max ≤ 0.011 sur 10 tranches, aucune tranche mal calibrée détectée.
Détail dans `docs/JOURNAL.md`.

### J34 — Intervalles de confiance (Wilson) sur les win_rate affichés ✅
**Fichiers** : `src/matchup/engine.py` (`_confront_axis`, nouvelle fonction
`wilson_interval(k, n, confidence=0.90)`), `src/matchup/report.py` (afficher
l'IC à côté de chaque win_rate).
**Action** : chaque `value_win_rate`/`value_baseline` s'accompagne de son IC.
**Source** : Wilson (1927), §2. **Critère de succès** : test vérifiant que
l'IC se resserre quand `n` augmente (données synthétiques) ; rapport réel
affichant les IC sans casser le format existant.
**Résultat** : `wilson_interval(k, n, confidence)` (stdlib `statistics.NormalDist`,
pas de nouvelle dépendance) exposé sur `value_win_rate`/`value_baseline` de
chaque assertion (`value_win_rate_lo/hi`, `value_baseline_lo/hi` dans
`_AXIS_COLS`, renommées `return_*`/`return_baseline_*` côté service). `Matchup`
porte désormais `confidence` (défaut 0.90), propagé au libellé `[ICxx% lo–hi%]`
du rapport. Validé sur données réelles (Djokovic vs Federer, 1500 matchs) :
IC affichés pour chaque situation sans casser le format (ex. n=8655 → IC90%
55–56% étroit ; n=381 → IC90% 52–61% large), cohérent avec le resserrement
attendu en fonction de `n`. Note perf (hors scope J34) : `build_player_model`
a pris ~150s pour 2 joueurs sur cet échantillon, dominé par le calcul
point-par-point de `point_importance` (J32, `iterrows` non vectorisé) —
signalé pour un futur jalon, pas corrigé ici.

### J35 — Test de significativité (bootstrap) sur les `edge` ✅
**Fichiers** : `src/matchup/engine.py` (nouvelle fonction
`bootstrap_edge_ci(...)`), tests associés.
**Action** : IC bootstrap (percentile, ≥500 tirages, seed fixée) sur chaque
`edge` affiché ; marquer les edges dont l'IC contient 0 comme "non
significatif" plutôt que de les présenter comme un avantage certain.
**Source** : Efron (1979), §2. **Critère de succès** : au moins un edge du
rapport Federer vs Nadal (déjà utilisé comme cas de validation) est
requalifié "non significatif" si son IC contient 0 — sinon documenter
pourquoi tous les edges affichés sont robustes.
**Résultat** : `bootstrap_edge_ci(win, n_value, base, base_n, pop_win, pop_n,
pop_base, pop_base_n, confidence, n_boot=1000, seed=42)` — bootstrap non
paramétrique EXACT (pas une approximation) : ré-échantillonner `n` essais
Bernoulli(p̂) avec remise est distributionnellement identique à tirer
Binomial(n, p̂), donc les 4 proportions qui composent `edge` sont chacune
ré-échantillonnées via `np.random.binomial`, `edge` recalculé à chaque tirage,
IC percentile. `_confront_axis` expose `edge_lo/hi` et `edge_significant`
(True ssi l'IC exclut 0) ; le rapport annote `[avantage NON SIGNIFICATIF...]`
quand `edge_significant` est faux, sans filtrer les lignes (transparence, pas
suppression). Validation réelle (Djokovic vs Federer, 400 matchs) : sur 19
assertions affichables (edge>0, n≥30), **18/19 sont requalifiées non
significatives** une fois le bootstrap appliqué — seule l'assertion la plus
large (n=69 vs n=154, edge +14.0 pts) survit. Constat honnête et important :
le seuil `n≥30` (ADR-005) laisse passer beaucoup d'assertions dont l'edge
n'est en réalité pas distinguable du bruit — motive directement J36.

### J36 — Justifier le plancher `n≥30` par une marge d'erreur ciblée ✅
**Fichiers** : `docs/ADR.md` (mise à jour ADR-005), `src/models/sequences.py`
et `src/matchup/engine.py` (le plancher peut rester une constante, mais
dérivée, pas choisie à vue).
**Action** : calculer, pour `n=30` et les win_rate typiquement observés dans
`ten`, la largeur de l'IC Wilson correspondante (réutilise J34) ; documenter
si c'est une marge acceptable ou s'il faut relever le plancher.
**Source** : Cohen (1988), §3. **Critère de succès** : ADR-005 mis à jour avec
un chiffre de marge d'erreur explicite ("n≥30 garantit ±X points à 90% dans
notre régime"), pas seulement "30 semble raisonnable".
**Résultat** : demi-largeur de l'IC de Wilson à `n=30`, 90% de confiance, pire
cas `p=0.5` → **±14.4 points**, sous la barre de ±15 pts visée — `n≥30` est
donc CONSERVÉ (ADR-005 §3), avec la table complète (0.30→0.70) documentée.
Nuance capitale découverte via J35 : ce plancher borne UNE proportion, pas la
différence-de-différences `edge` (4 proportions composées) — d'où la
répartition des rôles `n≥30` (filtre d'affichage) / `edge_significant`
(filtre de lecture, J35). Test de régression liant la constante `DEFAULT_FLOOR`
au calcul (`test_default_floor_bounds_wilson_half_width_to_target_margin`).

### J37 — Calibrer alpha/beta empiriquement + preuve de l'identité SQ/VACC ✅
**Fichiers** : `src/models/action_value.py` (grille de recherche `alpha`/
`beta` par validation croisée existante, ou dérivation Bayes empirique),
`docs/SCIENCE.md` (ajout de la preuve algébrique §5 de ce document).
**Action** : remplacer `alpha=20, beta=50` par des valeurs justifiées
(documenter la méthode retenue, option A ou B de §1) ; ajouter la preuve de
décomposition dans `SCIENCE.md`.
**Source** : Efron & Morris (1975), §1 ; preuve algébrique §5 de ce document.
**Critère de succès** : nouvelles valeurs d'`alpha`/`beta` documentées avec
leur justification ; tests de non-régression sur les jalons antérieurs
(Shot_IQ ≥ 0, décomposition exacte) toujours verts ; preuve visible dans
`SCIENCE.md`.
**Résultat** : `calibrate_alpha_beta(...)` (Option B, grid-search × validation
croisée minimisant le Brier hors-échantillon, réutilise `brier_score`/J33,
aucun nouveau solveur) implémenté et testé. Sur données réelles (service +
échange, 400 matchs) : le Brier varie de **moins de 0.0001** pour
`alpha ∈ [10, 320]`, et la combinaison "gagnante" de la grille **change selon
la graine** de répartition des plis (10, 40 ou 80 selon la graine testée sur
3 graines) — signature classique de bruit d'échantillonnage plutôt qu'un
optimum réel. Conclusion honnête : **`alpha=20, beta=50` sont CONSERVÉS**,
non pas parce qu'ils gagnent la grille, mais parce que la grille démontre
qu'aucune valeur ne fait significativement mieux dans ce régime — la valeur
historique est donc désormais justifiée par la donnée plutôt que choisie à
vue. Preuve algébrique SQ=VACC−coût déjà présente dans `SCIENCE.md` (ajoutée
en amont, réutilisée telle quelle ici).

---

## Références consolidées de ce document

- Efron, B. & Morris, C. (1975). *Data analysis using Stein's estimator and
  its generalizations*. JASA, 70(350), 311–319.
- Wilson, E.B. (1927). *Probable inference, the law of succession, and
  statistical inference*. JASA, 22(158), 209–212.
- Efron, B. (1979). *Bootstrap methods: Another look at the jackknife*. The
  Annals of Statistics, 7(1), 1–26.
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences*
  (2nd ed.). Erlbaum.
- Brier, G.W. (1950). *Verification of forecasts expressed in terms of
  probability*. Monthly Weather Review, 78(1), 1–3.
