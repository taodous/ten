# JOURNAL DE BORD — historique des jalons

> Historique détaillé J0→J15. Le contexte vivant est dans `CLAUDE.md` ;
> le suivi opérationnel courant dans `TODO.md`.

## Phase 0 — POC validation métrique (J0→J5) ✅

**J0 — Setup données MCP + structure projet** ✅
Structure de dossiers créée, repo MCP cloné dans `data/raw/`, `scripts/check_data.py`.
Volume réel = 1 284 276 points hommes ; schéma brut = 14 colonnes (les colonnes
dérivées `isAce`/`rallyCount`/`isUnforced`… ne sont plus pré-calculées, extraites en J1).
Les points sont découpés par décennie (`-to-2009`, `-2010s`, `-2020s`), consolidables.

**J1 — Parser les données brutes** ✅ (`loader.py`, `encoder.py`)
Chargement robuste + typage ; tokenizer `parse_sequence`, `classify_point`,
`derive_point_features` (reconstruit isAce, rallyCount, isUnforced, Ret, isSvrWinner),
`encode_rally` (format long par coup). Vainqueur reconstruit = `PtWinner` à 99,99 %
(200k points). 28 tests. ⚠️ `#`/`@` collé au service = retour adverse forcé/manqué →
le serveur gagne (`is_unret`), ≠ faute du serveur.

**J2 — Encoder le score en état de Markov** ✅ (`score_parser.py`)
`is_tiebreak_point`, `parse_point_score`, `encode_state(s)`. État RELATIF AU SERVEUR
(imposé par AD_IN/AD_OUT). Détection tie-break robuste (tie-breaks longs, super
tie-breaks, sets à avantages). Validation : 0 anomalie de token sur 1,28 M points.
14 tests (42 cumulés). ⚠️ le seul 1er point d'un super TB à jeux 0-0 classé jeu normal.

**J3 — V(s) et I(s)** ✅ (`markov.py`)
Solveur hiérarchique Point→Jeu→Set→Match. `prob_win_game/set/match`, `compute_V`
(P(perspective gagne le match)), `compute_I`. V(s) = win probability MATCH.
Validations : `prob_win_game(0.6)`=0.7357 (Newton & Aslam) ; symétrie exacte à 0.5 ;
monotonie ; BO5 amplifie le favori ; cohérence V/I à 1e-16 ; I(break point) ≫ I(banal).
15 tests (57 cumulés).

**J4 — SQ_t sur match réel** ✅ (`shot_quality.py`)
Modèle 2 niveaux : `V_match(s)` (Markov) + `v_point(t)` = P(serveur gagne | échange
atteint t coups), empirique (`RallyValueModel`). SQ_t = I(s)·Δv_point, attribué au
frappeur. Validations : télescopage Σ Δv = issue−base à 1e-17 ; winners SQ>0, fautes
SQ<0. 13 tests (70 cumulés). ⚠️ `v_point` basé sur position dans l'échange (pas de
tracking) ; découpage Shot_IQ/VACC posé mais non estimé.

**J5 — Validation POC (AUC vs baseline)** ✅ — **Phase 0 validée**
OOS split par match (5649/1883 matchs). base-rate AUC 0.500 ; baseline score-only
0.534 ; modèle de valeur **AUC 0.635 / logloss 0.626**. Gain AUC +0.10. Anti-fuite :
taux estimés sur train uniquement.

## Phase 1 — Extraction et encodage (J6→J10) ✅

**J6 — Profils situationnels agrégés** ✅ (`player_policy.py`)
`attach_player_identity`, `build_shot_table` (format long, rôle serveur/retourneur via
parité de `shot_index`, côté via parité des points), `serve_direction_profile` /
`rally_direction_profile`, `PlayerProfile`. Validation (Federer) : ad-court 1er service
53% wide / 40% T ; revers 45% croisé. 9 tests (79 cumulés). ⚠️ direction visée connue,
pas la zone d'origine ; patterns d'échange approximés par type × direction.

**J7 — Policy `pi_p(a|s)` par behavioral cloning** ✅ (`player_policy.py`)
`BCPolicy` (lissage de Dirichlet vers priori), `fit_population_policy`, `fit_policy`
(joueur lissé vers population), `evaluate_player_policy` (OOS). `pi_p` bat la policy de
population OOS pour tous les joueurs à fort volume (Nadal +0.076 log-loss en service,
+0.094 en échange). 7 tests (86 cumulés).

**J8 — `V(a|s)` anti-fuite, OOS** ✅ (`action_value.py`)
`ActionValueModel` (V(a|s) = P(frappeur gagne | action, contexte), shrinkage
cellule→contexte→global), `serve_value_events`/`rally_value_events`, `cross_val_values`
(CV par match). Validation (1200 matchs) : 1er service ≫ 2e (0.72 vs 0.51) ; T/wide >
body. OOS calibré, corr(V_oos, issue)=0.22 (pas de fuite). 8 tests (94 cumulés).
NB : `ActionValueModel` est **générique** (context_cols/action_col arbitraires) —
`rally_value_events` existe déjà mais ne conditionne que sur `shot_type`.

**J9 — Shot_IQ** ✅ (`shot_quality.py`)
`policy_support`, `shot_iq_from_models` (max_{a∈support} V(a|s) − V(a_chosen|s)),
`compute_shot_iq` (fold-wise par match). Validation (1500 matchs, service) : Shot_IQ≥0
partout ; 46% des coups ≈ 0. 4 tests (98 cumulés).

**J10 — VACC + décomposition + pression** ✅ — **Phase 1 terminée**
`add_decomposition` (VACC = y − V_chosen ; SQ = y − V_best ; SQ = VACC − Shot_IQ_cost,
vérifiée à 5.5e-17), `point_pressure`. Analyse : sous break point, le coût décisionnel
ne se dégrade pas, le résidu d'exécution baisse → la pression frappe surtout
l'EXÉCUTION. 2 tests (100 cumulés). ⚠️ VACC = proxy-résidu (ADR-001).

## Phase 2 — MVP matchup (J11→J15) ✅

**J11 — `PlayerModel`** ✅ (`player_model.py`)
`MatchupReferences` + `build_references` (population, calculée une fois), `PlayerModel`
+ `build_player_model` (par joueur). Agrégats : tendances de service, `pi_p`,
prévisibilité (entropie), valeur de service, force de retour, profil pression
Shot_IQ/VACC (anti-fuite en excluant les matchs du joueur). Validation (Djokovic) :
retour body 48.8% > wide 38% > T 37%. 3 tests (103 cumulés).

**J12 — Moteur matchup** ✅ (`engine.py`)
`build_matchup` (+ `find_exploitation_zones`/`find_risk_zones`). `_confront` balaie
toutes les directions (≥ min_freq) ; impact = fréquence × edge ; edge = taux de retour
adverse − sa moyenne. Bloc 2 (Y sert, X retourne), Bloc 3 (X sert, Y retourne),
`_pressure_fragility`. Validation (Alcaraz vs Djokovic) : exploit n°1 = 2e service body
de Djokovic (edge +0.081). 6 tests (109 cumulés). ⚠️ **limité au service/retour**.

**J13 — Générateur de rapport 3 blocs** ✅ (`report.py`)
`generate_report`/`render_report`, `render_opponent_profile`/`render_exploitation`/
`render_risks`. Chaque assertion sourcée (métrique + n). Sortie ASCII-robuste.
5 tests (114 cumulés).

**J14 — Visualisations** ✅ (`viz/heatmaps.py`, `viz/charts.py`)
`serve_direction_heatmap`, `return_strength_chart`, `pressure_chart`,
`matchup_impact_chart`, `plot_win_probability`. Retournent des `Figure`. 5 tests
headless (119 cumulés). ⚠️ grille de zones fine non tracée (tracking, ADR-002).

**J15 — Démo bout-en-bout** ✅ — **Phase 2 terminée**
`notebooks/04_matchup_report.ipynb` exécutable. Djokovic vs Federer : exploit = 2e
service body de Federer (edge +0.084). Rapport + 4 figures rendus.

## Phase 3 — Enrichissement tactique (J16→J24) ✅

**J16 — Fix cellules dupliquées** ✅ (`engine.py`, `player_model.py`)
Cause racine : assertions par contexte de service (côté×balle×direction) mais force
de retour keyée plus grossièrement → chiffres identiques entre assertions. Clé de
retour portée au contexte de service COMPLET (`serve_side`×`serve_num`×direction) ;
chaque assertion a sa propre sous-population. Edge en différence-de-différences vs la
population (retire l'effet structurel « le corps est mieux retourné partout »). Test
`test_no_duplicated_return_cells_across_serve_sides` (échoue avant, passe après). 121 tests.

**J17 — Axe offensif/défensif** ✅ (`encoder.py`, `player_policy.py`)
`off_def_band` ∈ {repoussé < neutre < dans_le_court < filet}, bande ORDINALE (pas
métrique, ADR-004 §1) reconstruite depuis les marqueurs MCP (position `+`/`-`/`=`,
familles de filet, lob, profondeur du coup reçu). Exposée dans `build_shot_table`.
Validation réelle : neutre 81%, filet 5% ; Federer 11% filet vs Nadal 4%. 124 tests.

**J18 — Taxonomie de palette** ✅ (`player_policy.py`)
`shot_palette` → (game_phase, skill_type) depuis type MCP + position + bande + coup
reçu. `palette_profile` : fréquence de chaque compétence par phase. Validation :
Federer volée 4.7% + approche 3.9% vs Nadal 1.5% + 2.2%. 126 tests.

**J19 — Contexte d'échange enrichi pour V(a|s)** ✅ (`action_value.py`)
`rally_value_events` conditionne V(a|s) sur `RALLY_CONTEXT` = [shot_type, off_def_band,
game_phase, importance] — passé en `context_cols` à `ActionValueModel` (pas de nouvel
estimateur, ADR-004 ancrage). Anti-fuite (CV par match) inchangée. Validation réelle :
V_oos calibrée (0.4789 = taux réel), corr(V_oos, issue)=0.062. 128 tests.

**J20 — Séquences tactiques** ✅ (`sequences.py`, nouveau)
Unité = paire de coups consécutifs, lue du point de vue d'un joueur de référence
(ADR-005). `shot_value_table` (Δv télescopique, Σ = issue−base), `extract_pairs`
(Δv orientés référence, `seq_value` = somme), `attach_pair_decomposition` (Shot_IQ/
VACC du coup de référence). Tests : télescopage, coup décisif > 0 pour le vainqueur. 134 tests.

**J21 — Repli hiérarchique** ✅ (`sequences.py`)
`hierarchical_sequence_value` : niveau complet → contexte → global ; valeur lue au
niveau retenu, lissage RÉUTILISANT `ActionValueModel` (alpha/beta), `context_level`
exposé (ADR-005 §1). Test : cellule rare retombe sur contexte/global, fréquente garde
complet. 135 tests.

**J22 — Détection hybride de patterns** ✅ (`sequences.py`)
(a) Catalogue nommé (serve+1, approche→volée, amortie→lob, retour→filet, passing) par
matcheurs explicites sur les coups consécutifs du joueur. (b) n-grammes émergents
(bande/phase/compétence) sous seuil plancher (ADR-005 §2). Validation : Federer
serve+1=1164, approche→volée=345, passing=128. 137 tests.

**J23 — Moteur matchup généralisé + seuil plancher** ✅ (`engine.py`, `player_model.py`)
`_confront` refactorisé en `_confront_axis` générique (service ET échange). `PlayerModel`
gagne `rally_profile` (tendance de fond par bande) et `rally_defense` (P(gagne | subit
(bande, direction)), miroirs du couple service/retour). `build_matchup` ajoute
`exploit_rally`/`risks_rally` + seuil plancher (`below_floor`) ; `displayable()` exclut
les assertions sous plancher. Validation réelle (Federer vs Nadal) : assertions
d'échange sourcées (n 379-5872), zéro doublon, zéro sous-plancher affiché. 138 tests.

**J24 — Rapport + visualisations enrichis** ✅ — **Phase 3 terminée**
`PlayerModel` gagne `palette` + `off_def`. Rapport : Bloc 1 section Style (axe off/déf +
palette par phase), Blocs 2/3 section « En échange » (assertions rally sourcées, floor
appliqué). Viz : `palette_chart` (compétence×phase) + `rally_impact_chart`. Démo réelle
Federer vs Nadal rendue de bout en bout (rapport 3 blocs enrichis + 6 figures). 141 tests.

**J32 — Branchement de I(s) dans le pipeline** ✅ (`importance.py`, `shot_quality.py`)
`importance.py` n'est plus un skeleton : `compute_point_importance` évalue I(s) par point
en délégant à `markov.point_importance` (source unique du solveur, pas de duplication) ;
`tag_pressure_points` ajoute `point_importance` (continu) + `is_high_importance` (au-dessus
du 75e percentile empirique, pas un seuil arbitraire) ; `pressure_effect` compare
Shot_IQ/VACC/SQ par tercile d'importance. `shot_quality.point_pressure` expose désormais
`point_importance` **en plus** des drapeaux discrets (`break_point`/`is_tiebreak`/
`high_pressure` inchangés). ADR-006 (I(s) continu + catégories cohabitent). Tests :
symétrie serveur/retourneur de I(s), cohérence (I(s) plus fort sur break points),
non-régression des drapeaux ; vérifié sur match réel (Davydenko vs Del Potro 2009,
I(s) 0.005-0.14, moyenne plus haute sous pression). 154 tests.

**J33 — Diagnostics de calibration de V(a|s)** ✅ (`action_value.py`)
Une corrélation OOS modeste (0.22 à J8, 0.062 après enrichissement à J19) ne dit
rien de la calibration. `brier_score(model, events)` et `reliability_table(model,
events, n_bins=10)` réutilisent `cross_val_values` en interne (le `model` passé
sert de gabarit d'hyperparamètres — colonnes, vocabulaire, shrinkage — jamais de
prédicteur direct en-échantillon) : même schéma anti-fuite, zéro nouveau risque.
Validation réelle (échantillon de 400 matchs, `n_folds=5`, seed=42) :
- **Service** : Brier=0.220 (baseline constante 0.25) ; bien calibré, `|gap|`
  max=0.0066 sur 10 tranches.
- **Échange enrichi** : Brier=0.249 (quasi baseline, cohérent avec la faible
  corrélation de J19 — le contexte enrichi discrimine peu en probabilité brute
  malgré une bonne calibration) ; `|gap|` max=0.0111 sur 10 tranches.
Aucune tranche mal calibrée détectée dans les deux cas (tous les écarts <
1.2 point de probabilité) — la conclusion est donc "bien calibré, faiblement
discriminant" plutôt qu'un problème de calibration à corriger. Tests : Brier
sous baseline avec contexte informatif, proche de la baseline sans signal,
anti-fuite (scénario match "gagne tout" ne fait pas chuter artificiellement le
score), écarts de fiabilité petits sur données calibrées, cas vides. 161 tests.

**J34 — Intervalles de confiance de Wilson sur les win_rate** ✅ (`engine.py`, `report.py`)
Les `edge`/`win_rate` du rapport n'indiquaient jamais si un écart était
distinguable du bruit d'échantillonnage. `wilson_interval(k, n,
confidence=0.90)` (stdlib `statistics.NormalDist`, aucune nouvelle dépendance)
calcule l'IC d'une proportion — plus fiable que l'approximation normale quand
`n` est petit ou la proportion proche de 0/1 (régime des cellules matchup, 30 à
quelques centaines de points ; Wilson 1927, `docs/MATH_RIGOR.md` §2).
`_confront_axis` calcule désormais l'IC de `value_win_rate` (k=win×n_value) ET
de `value_baseline` (approximation : moyenne pondérée sur plusieurs directions
traitée comme une proportion de taille = effectif total du contexte) ;
`_baseline_by_context` renvoie `(moyenne, n)` au lieu d'un scalaire.
`Matchup.confidence` (défaut 0.90) est propagé au rapport, qui affiche
`[ICxx% lo–hi%]` à côté de chaque win_rate/baseline (service ET échange), sans
changer le format historique (toujours testé par `in`, pas d'égalité stricte).
Validation réelle (Djokovic vs Federer, 1500 matchs, ~4 min de pipeline) : IC
affichés sur toutes les situations, se resserrant avec `n` (ex. n=8655 → IC90%
55–56% ; n=381 → IC90% 52–61%). Note perf hors-scope : `build_player_model` a
pris ~150s pour les 2 joueurs, dominé par le calcul point-par-point de
`point_importance` (J32, boucle `iterrows` non vectorisée sur ~255k points ×2)
— à optimiser dans un futur jalon, pas dans J34. Tests : IC contient
l'estimation ponctuelle, se resserre avec `n`, s'élargit avec la confiance
visée, cas limites (k=0, k=n, n=0), colonnes IC présentes sur les assertions
réelles du moteur, `confidence` personnalisée propagée au libellé du rapport.
170 tests.

**J35 — Test de significativité bootstrap sur les edges** ✅ (`engine.py`, `report.py`)
Un `edge` affiché ("+8.1 pts") ne disait jamais s'il était distinguable du
bruit. `bootstrap_edge_ci(win, n_value, base, base_n, pop_win, pop_n, pop_base,
pop_base_n, confidence, n_boot=1000, seed=42)` : bootstrap non paramétrique
**exact** (pas une approximation) — ré-échantillonner `n` essais Bernoulli(p̂)
avec remise est distributionnellement identique à tirer Binomial(n, p̂), donc
les 4 proportions composant `edge` sont chacune ré-échantillonnées via
`np.random.binomial`, `edge` recalculé à chaque tirage, IC percentile (Efron
1979, `docs/MATH_RIGOR.md` §2). `_confront_axis` expose `edge_lo/hi` et
`edge_significant` (True ssi l'IC exclut 0) ; le rapport annote
`[avantage NON SIGNIFICATIF, l'IC bootstrap contient 0]` SANS filtrer la ligne
(transparence, pas suppression — un edge non significatif reste visible mais
correctement qualifié). Validation réelle (Djokovic vs Federer, 400 matchs) :
sur 19 assertions affichables (edge>0, n≥30, seuil ADR-005), **18/19 sont
requalifiées non significatives** une fois bootstrappées — seule l'assertion
la plus large (n=69 vs n=154, edge +14.0 pts) survit. Constat honnête et
important : le plancher `n≥30` filtre bien le bruit sur CHAQUE proportion
individuelle mais ne garantit rien sur la significativité de leur combinaison
en diff-in-diff — motive directement J36. Tests : IC contient/exclut 0 selon
la force et l'effectif de l'edge (synthétique), se resserre avec `n`,
déterministe à graine fixée, cas NaN, cohérence `edge_significant` ↔ IC,
annotation présente/absente dans le rapport selon la significativité. 178 tests.

**J36 — Justifier le plancher n≥30 par une marge d'erreur ciblée** ✅ (`docs/ADR.md`)
`ADR-005` fixait `n≥30` sans jamais calculer la marge réelle malgré l'intention
affichée (« à calibrer empiriquement »). Calcul (réutilise `wilson_interval`,
J34) : demi-largeur de l'IC de Wilson à 90% de confiance, `n=30`, sur la plage
de `win_rate` observée dans `ten` (0.30–0.70) → **±13.3 à ±14.4 points** (pire
cas `p=0.5`). Conclusion : `n≥30` garantit une demi-largeur d'au plus ≈±14.4
pts, sous la cible ±15 pts (Cohen 1988, `docs/MATH_RIGOR.md` §3) — le plancher
est **conservé à 30**, désormais justifié par un chiffre plutôt qu'un « ça
semble raisonnable ». Nuance capitale apportée par J35 : ce plancher borne la
précision d'UNE proportion, pas celle de `edge` (différence-de-différences de
4 proportions dont les incertitudes se composent) — d'où deux garde-fous
complémentaires et non substituables : `n≥30` filtre l'AFFICHAGE (une
assertion sous ce seuil n'est jamais montrée), `edge_significant` (J35) filtre
la LECTURE (un edge affiché mais non significatif est annoté, pas présenté
comme un avantage certain). ADR-005 §3 documente la table complète et cette
répartition des rôles. Test de régression liant `DEFAULT_FLOOR` au calcul
Wilson (échoue si la constante est changée sans recalibrer la marge). 180 tests.

**J37 — Calibrer alpha/beta empiriquement + preuve SQ/VACC** ✅ (`action_value.py`)
`alpha=20, beta=50` du shrinkage de `ActionValueModel` étaient fixés à la main
(`docs/MATH_RIGOR.md` §1). `calibrate_alpha_beta(events, context_cols,
action_col, actions, alpha_grid, beta_grid, n_folds, seed)` : Option B
pragmatique — grid-search par validation croisée minimisant le score de Brier
hors-échantillon (réutilise `brier_score`/J33, zéro nouveau solveur ; les
modèles de la grille ne sont pas `.fit()` avant l'appel, `brier_score` ne lit
que leurs hyperparamètres). Validation réelle (service + échange, 400 matchs,
grille `alpha∈{10,20,40,80,160,320,640}`, `beta` fixé à 50) : le Brier varie de
**moins de 0.0001** sur toute la plage `alpha∈[10,320]` (dégradation visible
seulement à 640) ; en répétant la recherche sur 3 graines de répartition des
plis, la combinaison "gagnante" **change à chaque fois** (10, 40 puis 80) —
signature classique de bruit d'échantillonnage plutôt qu'un optimum réel.
Conclusion honnête (même pattern qu'à J33 : documenter ce qui est vrai, pas
forcer un résultat) : **`alpha=20, beta=50` sont CONSERVÉS**, non parce qu'ils
gagnent la grille, mais parce que la grille démontre qu'aucune valeur ne fait
mieux dans ce régime — désormais justifiés par la donnée plutôt que choisis à
vue (Efron & Morris 1975). La preuve algébrique de l'identité
`SQ_t = VACC_t − Shot_IQ_cost_t` était déjà présente dans `docs/SCIENCE.md`
(ajoutée en amont de J32) ; réutilisée telle quelle, non dupliquée. Tests :
forme et auto-cohérence de la grille (argmin exact), un fort shrinkage bat un
shrinkage quasi nul quand l'action est du bruit pur (effet large et robuste,
contrôle positif de la méthode), repli sur cas vide. Non-régression vérifiée :
Shot_IQ ≥ 0 et décomposition SQ=VACC−coût toujours vertes. 183 tests —
**Phase 5 « rigueur statistique » COMPLÈTE (J32→J37)**.

**J39 — Réduire la variance de `edge` par shrinkage avant bootstrap** ✅
(`action_value.py`, `engine.py`, ADR-007 §1, `docs/EDGE_RELIABILITY.md` §2)
`edge` = différence-de-différences de 4 proportions → 4 variances qui
s'additionnent → IC bootstrap trop large (18/19 non significatifs à J35). Au
lieu de bootstrapper des ratios bruts `k/n`, on RÉGULARISE d'abord les 4
proportions par le même shrinkage empirique que `V(a|s)` (cellule → contexte →
global, `alpha=20`/`beta=50` calibrés J37 — aucun nouvel estimateur). Deux
briques : (1) `ActionValueModel.fit_cells(cells)` alimente le modèle depuis des
cellules DÉJÀ agrégées (`n`, `win_rate`) — le moteur n'a que des proportions,
pas les décisions individuelles — en reproduisant exactement `fit` sur
événements dépliés (cœur commun `_apply_shrinkage`, testé) ; (2)
`bootstrap_edge_ci(..., shrink=_EdgeShrinkage(...))` ré-applique le shrinkage à
CHAQUE tirage (`p_shrunk = (k + force·ancre)/(n + force)`), ce qui propage la
réduction de variance `(n/(n+force))²`. `_confront_axis` calcule `edge` sur les
valeurs shrinkées ; les ratios BRUTS restent affichés (`value_win_rate`/
`value_baseline` + IC Wilson, J34/J38 non touchés).
**Résultat chiffré (Djokovic vs Federer, 400 matchs, RandomState(0), mêmes
conditions que J35)** : edges affichables 19 → 20, **significatifs 1 → 2**
(critère « augmente strictement » ✅). Avant : seul `ad/2nd T` (+14.0 pts,
n=69) survivait ; après : `ad/2nd T` +11.9 pts [IC90% +3.8/+20.6] ET
`deuce/2nd wide` +8.0 pts [IC +0.2/+16.0]. **Pas d'aplatissement** : les écarts
tactiques réels restent lisibles (win shrinké 0.63 vs baseline 0.52 sur le T).
**Effet secondaire assumé et documenté** : le shrinkage tirant la cellule
joueur (petite) plus fort que la population (grande), le dé-biais structurel
n'est plus une soustraction EXACTE — un motif purement structurel laisse un
résidu d'edge des deux signes de ±1-2 pts au lieu de 0 pile. Ce résidu est petit
et NON significatif, donc jamais lu comme un constat robuste : la
significativité (J35), pas le signe de `edge`, est le garde-fou (test structurel
réécrit en ce sens). Le 2ᵉ edge significatif (`deuce/2nd wide`, borne basse
+0.2 pt) est marginal — à surveiller si un contrôle des comparaisons multiples
(Benjamini-Hochberg, `EDGE_RELIABILITY.md` §1) est ajouté. Tests : `fit_cells`
== `fit` déplié + cas vide ; bootstrap shrinké resserre l'IC et tire l'edge vers
0 ; `_confront_axis` shrinke l'edge sans toucher l'affichage brut ;
non-régression `edge_significant ⇒ edge≠0` + signe cohérent (IC et win>base) ;
test structurel adapté au nouveau garde-fou. 189 tests.

**J40 — Ancrage joueur→population : dé-biais structurel EXACT restauré** ✅
(`engine.py`, ADR-007 §1, `docs/EDGE_RELIABILITY.md` §2)
Suite directe de l'effet secondaire de J39 (résidu structurel des deux signes).
La cause était la CIBLE du shrinkage : en mode « self » (J39) le joueur est tiré
vers SES propres moyennes et la population vers les SIENNES, chacune à sa force
→ aucune compensation algébrique. Nouveau mode « pop » (défaut, `shrink_mode`
paramétrable) : le JOUEUR est ancré vers la POPULATION (`win`→`pop_win`,
`base`→`pop_base`) et la population est FIGÉE comme référence (non
ré-échantillonnée, `_EdgeShrinkage.resample_pop=False`). Un motif purement
structurel (joueur = population) redonne alors `edge = 0` EXACTEMENT — au point
comme à chaque tirage bootstrap : `win_s = (n·pop_win + α·pop_win)/(n+α) =
pop_win`. La garantie J16 est restaurée SANS perdre la réduction de variance de
J39. Refacto : `_edge_and_shrink(mode, ...)` centralise le calcul des 4 valeurs
régularisées + l'objet de shrinkage pour les deux modes ; `bootstrap_edge_ci`
gagne le régime « population fixe » (les termes pop ne sont ni tirés ni
régularisés). **Vérification (Djokovic vs Federer, self vs pop côte à côte,
mêmes modèles)** : edges significatifs INCHANGÉS (pop n'ajoute pas de signal —
sur vraies cellules `n≫α`, self≈pop) et AUCUN aplatissement (std des edges
affichés ≈ identique). Sur un motif structurel synthétique : edge −0.0163 (self)
→ **+0.000000** (pop), IC centré sur 0. **Compromis assumé** : en mode « pop »
l'IC ignore formellement la variance d'échantillonnage de la population (traitée
comme fixe) — négligeable car sa taille est 10-50× la cellule joueur. Le gain de
J40 est donc de CORRECTION/interprétabilité (garantie J16 rétablie), pas de
signal supplémentaire. Tests : dé-biais exact `edge≈0` en pop + résidu non nul en
self + garde-fou (non-significativité) intact dans les deux modes ; test
structurel J39 renforcé (assert `|edge|<1e-9`). Mode « self » conservé via
`shrink_mode="self"`. 190 tests.