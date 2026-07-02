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