# TODO — Prochaines étapes

> Liste vivante des prochains jalons. Je coche les cases au fur et à mesure que
> les actions sont complétées. Convention identique à la Phase 0 (un jalon = un
> jour de travail `J*`, avec critère de succès explicite).
>
> **Statut Phase 0 : ✅ COMPLÈTE (J0→J5).** Voir `report.txt` et `CLAUDE.md`.
> **Statut Phase 1 : ✅ COMPLÈTE (J6→J10).**
> **Statut Phase 2 : ✅ COMPLÈTE (J11→J15).**
> **Statut Phase 3 (enrichissement tactique) : ✅ COMPLÈTE (J16→J24).**
> **Phase 5 (rigueur statistique, `docs/MATH_RIGOR.md`) : ✅ COMPLÈTE (J32→J37).**
> **Prochaine phase (produit) : Phase 4 — Produit commercial (backlog, tracking + licence).**

---

## Phase 1 — Extraction et encodage

Objectif global : passer du modèle de **valeur** (Phase 0) au modèle de **joueur**.
Construire les politiques décisionnelles `π_p(a|s)` de chaque joueur, puis poser
les fondations du découpage Shot_IQ (décision) / VACC (exécution).

### J6 — Profils situationnels agrégés (`src/models/player_policy.py`) ✅
Premier livrable sur données MCP existantes (pas de tracking requis).
- [x] Extraire, par joueur, les tendances directionnelles de service par côté
      (Deuce / Avantage) et par balle (1er / 2e).
- [x] Extraire les patterns en échange (type + direction du coup).
- [x] Pondérer / annoter chaque tendance par sa **taille d'échantillon** (n / n_group / freq).
- [x] Tests unitaires (9, agrégats reproductibles sur données synthétiques).
- [x] Notebook `03_player_profiles.ipynb` exécutable de bout en bout.
- **Critère de succès** : pour un joueur donné, table directionnelle de service
      (Deuce/Avantage × T/corps/large) + table de patterns en échange, avec n. ✅
      *(validé sur Federer : ad-court 1er service 53% wide / 40% T ; revers 45% croisé.)*

### J7 — Politique décisionnelle `π_p(a|s)` par behavioral cloning ✅
- [x] Définir l'espace d'états `s` (contexte : côté/balle de service, type de coup)
      et d'actions `a` (direction) — `serve_decisions` / `rally_decisions`.
- [x] Entraîner `π_p` par behavioral cloning sur l'historique de chaque joueur (`BCPolicy`).
- [x] Gérer la rareté (lissage de Dirichlet vers la policy de population, force `alpha`).
- [x] Validation hors-échantillon : log-loss de `π_p` vs population (`evaluate_player_policy`).
- [x] Tests unitaires (7) + intégration au notebook `03` (sections 7→10).
- **Critère de succès** : `π_p` prédit l'action choisie mieux que la baseline de
      population, hors-échantillon, sur ≥ 1 joueur à fort volume. ✅
      *(atteint sur TOUS les joueurs testés : service Nadal +0.076 / Djokovic +0.031 ;
      échange Nadal +0.094 de gain log-loss.)*

> **Réorientation (ADR-001 / ADR-002, voir CLAUDE.md §12)** : Shot_IQ et VACC sont
> estimés **exclusivement sur MCP, sans tracking**. L'ancien J8 « sourcing tracking »
> sort du chemin critique (→ backlog ADR-002). La fin de Phase 1 porte désormais sur
> le modèle de valeur d'action `V(a|s)`, Shot_IQ, et VACC par résidu.

### J8 — Modèle de valeur d'action `V(a|s)` (anti-fuite) — `src/models/action_value.py` ✅
Fondation de Shot_IQ : la valeur empirique d'une action dans un contexte.
- [x] Définir `V(a|s)` = P(le frappeur gagne le point | action `a`, contexte `s`),
      par shrinkage empirique (cellule → contexte → global), bornée [0,1].
- [x] **Anti-fuite** : `cross_val_values` estime la valeur par validation croisée
      par match → aucun point n'entre dans sa propre valeur d'action.
- [x] Repli sur contexte puis global pour les cellules/contextes rares.
- [x] Tests unitaires (8 : anti-fuite, bornes, replis, shrinkage, attribution issue).
- **Critère de succès** : `V(a|s)` estimé OOS sans fuite, valeurs d'action
      cohérentes. ✅ *(service : 1er ≫ 2e, T/wide > body ; OOS calibré, corr(V_oos,
      issue)=0.22 → pas de fuite.)*

### J9 — Shot_IQ (qualité de décision) — `src/models/shot_quality.py` ✅
- [x] `Shot_IQ_t = max_{a ∈ support(π_p)} V(a|s) − V(a_chosen|s)` (`shot_iq_from_models`).
- [x] **Sélection** : `policy_support` restreint le max au support de `π_p` (J7).
- [x] Brancher `π_p` (J7) + `V(a|s)` (J8) ; `compute_shot_iq` fold-wise par match.
- [x] Tests unitaires (4 : non-circularité, a_chosen optimal → 0, discrimination).
- **Critère de succès** : Shot_IQ calculé par coup, non circulaire, distribution
      sensée. ✅ *(≥0 partout ; 46% ≈ 0 ; par direction T=0 < wide=0.02 < body=0.11.)*

### J10 — VACC par résidu + décomposition + analyse pression — notebook + `shot_quality.py` ✅
- [x] `VACC = y − V_chosen` ; `SQ = y − V_best` ; identité `SQ = VACC − Shot_IQ_cost`
      (`add_decomposition`), vérifiée à 5.5e-17.
- [x] Analyser Shot_IQ vs VACC **sous pression** (`point_pressure` : break point,
      tie-break) — la thèse différenciante.
- [x] Notebook `03` étendu (sections 11→13) exécutable de bout en bout.
- [x] VACC présenté explicitement comme **proxy-résidu** (limite ADR-001).
- **Critère de succès** : décomposition cohérente + effet pression distinct. ✅
      *(sous break point : Shot_IQ_cost ↓ 0.0116 / VACC ↓ 0.0275 — la pression frappe
      surtout l'exécution.)*

---

## Phase 2 — MVP matchup

Objectif global : produire, pour un matchup X vs Y, un **rapport pré-match en 3 blocs**
(CLAUDE.md §2), entièrement fondé sur les briques Phase 1 (π_p, V(a|s), Shot_IQ, VACC).
Architecture : données → modèles joueur X/Y → moteur matchup → générateur de rapport
(CLAUDE.md §6). MVP = un rapport réel, lisible, chaque assertion sourcée par une
métrique + sa taille d'échantillon.

### J11 — Modèle joueur agrégé `PlayerModel` — `src/models/player_model.py` ✅
Couche réutilisable qui assemble tout ce qu'un joueur « est », matériau des 3 blocs.
- [x] Agréger par joueur : profil de service (J6), policy `π_p` (J7), valeur de
      service + force de retour (J8), profil Shot_IQ/VACC normal vs pression (J9/J10).
- [x] Exposer prévisibilité (entropie de π_p), valeurs, et forces/faiblesses.
- [x] `MatchupReferences` (population calculée une fois) + `build_player_model` à bas coût.
- [x] Tests unitaires (3 : entropie, force de retour, assemblage).
- **Critère de succès** : `PlayerModel(joueur)` interrogeable, construit pour un
      joueur réel. ✅ *(Djokovic : retour body>wide>T, T meilleure valeur service, SQ<0
      sous pression.)*

### J12 — Moteur matchup — `src/matchup/engine.py` ✅
Confronte X et Y pour produire le matériau des Blocs 2 et 3.
- [x] **Bloc 2 (zones d'exploitation)** : Y sert une direction fréquente × X la punit
      en retour (edge > 0). `find_exploitation_zones` / `build_matchup`.
- [x] **Bloc 3 (risques)** : symétrique (X sert × Y punit) + fragilité pression de X
      (`_pressure_fragility`) face à la capacité de retour de Y.
- [x] Chaque situation **quantifiée** (freq, edge, impact) + **tailles d'échantillon** ; tri par impact.
- [x] Tests unitaires (6, deux `PlayerModel` synthétiques).
- **Critère de succès** : listes ordonnées exploit/risques chiffrées avec n. ✅
      *(Alcaraz vs Djokovic : exploit = 2e service body de Djokovic ; risque = body d'Alcaraz.)*

### J13 — Générateur de rapport 3 blocs — `src/matchup/report.py` ✅
- [x] **Bloc 1** (profil de Y : service/retour/pression), **Bloc 2**, **Bloc 3** en markdown
      (`render_opponent_profile`, `render_exploitation`, `render_risks`, `render_report`).
- [x] Patterns textuels **actionnables** ; chaque assertion sourcée (métrique + n).
- [x] Tests unitaires (5 : helpers, structure 3 blocs, sourcing, cas sans opportunité).
- **Critère de succès** : rapport 3 blocs lisible et entièrement sourcé. ✅
      *(Alcaraz vs Djokovic : Bloc 2 « attaquer 2e service body 49% vs 41% +8.1 pts ».)*

### J14 — Visualisations — `src/viz/heatmaps.py`, `src/viz/charts.py` ✅
- [x] Heatmap directions de service par contexte (`serve_direction_heatmap`) ; barres
      force de retour (`return_strength_chart`) ; décision vs exécution sous pression
      (`pressure_chart`) ; impact matchup (`matchup_impact_chart`) ; trajectoire (`plot_win_probability`).
- [x] Retournent une `Figure` matplotlib, intégrables au rapport ; tests headless (Agg).
- **Critère de succès** : figures lisibles pour un joueur/matchup. ✅
      *(rendus PNG réels Alcaraz vs Djokovic ; heatmap = 1er service wide/T vs 2e body.)*

### J15 — Démo matchup bout-en-bout — `notebooks/04_matchup_report.ipynb` ✅
- [x] Rapport complet pour un **matchup réel** (Djokovic vs Federer), visuels inclus.
- [x] Pipeline enchaîné : données → `PlayerModel` X/Y → moteur → rapport 3 blocs + 4 figures.
- [x] Notebook exécutable de bout en bout (X/Y = joueurs à fort volume de l'échantillon).
- **Critère de succès (MVP Phase 2)** : rapport pré-match complet (3 blocs + visuels)
      généré pour un matchup réel, exécutable de bout en bout. ✅

---

## Phase 3 — Enrichissement tactique (J16→J24) ✅

Objectif atteint : passer d'un scouting centré service à une **analyse tactique
globale** (séquences d'échange conditionnées au contexte, ADR-003/004/005).

### J16 — Fix cellules dupliquées (`engine.py`, `player_model.py`) ✅
- [x] Diagnostic cause racine : clé de retour grossière vs assertions par contexte complet.
- [x] Force de retour stratifiée par contexte de service complet (côté×balle×direction).
- [x] Edge en différence-de-différences vs population (dé-biais structurel du corps).
- [x] Test échouant sur l'ancien comportement, passant après. ✅ *(121 tests)*

### J17 — Axe offensif/défensif (`encoder.py`, `player_policy.py`) ✅
- [x] `off_def_band` ordinale {repoussé<neutre<dans_le_court<filet} depuis indices MCP.
- [x] Exposée dans `build_shot_table`. ✅ *(neutre 81%, filet 5% ; Federer 11% vs Nadal 4%, 124 tests)*

### J18 — Taxonomie de palette (`player_policy.py`) ✅
- [x] `shot_palette` → (phase de jeu, compétence) ; `palette_profile` par joueur.
- [x] Validé : attaquant filet > fond en volée/approche. ✅ *(Federer 4.7%/3.9% vs Nadal 1.5%/2.2%, 126 tests)*

### J19 — Contexte d'échange enrichi pour `V(a|s)` (`action_value.py`) ✅
- [x] `rally_value_events` enrichi (origine, phase, off/déf, importance) en `context_cols`.
- [x] Anti-fuite (CV par match) préservée. ✅ *(V_oos calibrée, corr 0.062, 128 tests)*

### J20 — Séquences tactiques (`sequences.py`, nouveau) ✅
- [x] Paires de coups + Δv télescopique + `seq_value` agrégée + décomposition Shot_IQ/VACC.
- [x] Point de vue = joueur de référence (ADR-005). ✅ *(télescopage, signe vainqueur > 0, 134 tests)*

### J21 — Repli hiérarchique (`sequences.py`) ✅
- [x] `hierarchical_sequence_value` : complet → contexte → global, `context_level` exposé.
- [x] Lissage réutilisant `ActionValueModel` (alpha/beta). ✅ *(135 tests)*

### J22 — Détection hybride de patterns (`sequences.py`) ✅
- [x] Catalogue nommé (serve+1, approche→volée…) + n-grammes émergents sous plancher.
- [x] Validé : Federer serve+1=1164, approche→volée=345. ✅ *(137 tests)*

### J23 — Moteur matchup généralisé + seuil plancher (`engine.py`) ✅
- [x] `_confront_axis` générique (service ET échange), symétrique X/Y.
- [x] Seuil plancher (`below_floor`), `displayable()` ; rétrocompat service.
- [x] Validé Federer vs Nadal : échange sourcé, zéro doublon, zéro sous-plancher affiché. ✅ *(138 tests)*

### J24 — Rapport + visualisations enrichis (`report.py`, `viz/`) ✅
- [x] Bloc 1 Style (off/déf + palette) ; Blocs 2/3 « En échange » sourcés.
- [x] `palette_chart` + `rally_impact_chart` ; démo bout-en-bout réelle. ✅ *(141 tests)*

### J32 — Branchement de I(s) dans le pipeline (`importance.py`, `shot_quality.py`) ✅
- [x] `importance.py` implémenté (fin des `NotImplementedError`) : `compute_point_importance`
      (délègue à `markov.point_importance`), `tag_pressure_points` (+ `is_high_importance`
      = 75e percentile empirique), `pressure_effect` (Shot_IQ/VACC/SQ par tercile). *(ADR-006)*
- [x] `shot_quality.point_pressure` ajoute `point_importance` **en plus** des drapeaux
      discrets (non-régression `break_point`/`is_tiebreak`/`high_pressure`).
- [x] Symétrie serveur/retourneur + cohérence (I(s) > sur break points) testées ;
      `point_importance` vérifié sur match réel. ✅ *(154 tests)*

### J33 — Diagnostics de calibration de V(a|s) (`action_value.py`) ✅
- [x] `brier_score(model, events)` + `reliability_table(model, events, n_bins=10)`,
      réutilisant `cross_val_values` (même schéma anti-fuite, pas de nouveau risque).
- [x] Validé sur données réelles (400 matchs) : service Brier=0.220, échange
      Brier=0.249 (quasi baseline, cohérent avec la faible corrélation J19) ;
      les deux bien calibrés (`|gap|` max ≤ 0.011/10 tranches). ✅ *(161 tests)*

### J34 — Intervalles de confiance de Wilson sur les win_rate (`engine.py`, `report.py`) ✅
- [x] `wilson_interval(k, n, confidence=0.90)` (stdlib `NormalDist`, sans nouvelle
      dépendance) ; `value_win_rate`/`value_baseline` de chaque assertion s'accompagnent
      désormais de leur IC (`_AXIS_COLS`) ; `Matchup.confidence` propagé au rapport.
- [x] IC se resserre avec `n` (synthétique + réel) ; testé sur Djokovic vs Federer
      (1500 matchs) : format du rapport inchangé, IC affiché pour chaque situation. ✅ *(170 tests)*

### J35 — Test de significativité bootstrap sur les edges (`engine.py`, `report.py`) ✅
- [x] `bootstrap_edge_ci(...)` (bootstrap non paramétrique exact via Binomial,
      ≥500 tirages, seed fixée) ; `edge_lo/hi`, `edge_significant` dans `_AXIS_COLS` ;
      rapport annote `[avantage NON SIGNIFICATIF...]` sans filtrer les lignes.
- [x] Validé réel (Djokovic vs Federer, 400 matchs) : **18/19** assertions affichables
      (edge>0, n≥30) requalifiées non significatives une fois bootstrappées — motive J36. ✅ *(178 tests)*

### J36 — Justifier le plancher n≥30 par une marge d'erreur ciblée (`docs/ADR.md`) ✅
- [x] ADR-005 §3 : demi-largeur IC Wilson à n=30 (pire cas p=0.5) = ±14.4 pts à 90% —
      sous la cible ±15 pts, plancher **conservé** ; table 0.30→0.70 documentée.
- [x] Nuance J35 : le plancher borne une proportion, pas `edge` (diff-in-diff composée) —
      rôles distincts n≥30 (affichage) / edge_significant (lecture). Test de régression liant
      `DEFAULT_FLOOR` au calcul. ✅ *(180 tests)*

### J37 — Calibrer alpha/beta empiriquement + preuve SQ/VACC (`action_value.py`) ✅
- [x] `calibrate_alpha_beta(...)` (grid-search × CV, minimise Brier hors-échantillon,
      réutilise `brier_score`/J33, zéro nouveau solveur).
- [x] Réel (service+échange, 400 matchs) : Brier varie de <0.0001 pour alpha∈[10,320],
      le "gagnant" change selon la graine (10/40/80) -> bruit, pas un optimum. `alpha=20,
      beta=50` **conservés**, désormais justifiés par la donnée. Preuve SQ=VACC−coût déjà
      dans `SCIENCE.md`. ✅ *(183 tests — Phase 5 rigueur statistique COMPLÈTE, J32→J37)*

### J39 — Réduire la variance de `edge` par shrinkage avant bootstrap (`action_value.py`, `engine.py`) ✅
- [x] `ActionValueModel.fit_cells(cells)` : shrinkage depuis des cellules déjà
      agrégées (n, win_rate), cœur `_apply_shrinkage` partagé avec `fit` (zéro
      nouvel estimateur, ADR-007 §1).
- [x] `_confront_axis` calcule `edge` sur les 4 proportions SHRINKÉES ;
      `bootstrap_edge_ci(..., shrink=_EdgeShrinkage(...))` ré-applique le
      shrinkage à chaque tirage. Ratios bruts + IC Wilson d'affichage inchangés (J38).
- [x] Non-régression : `edge_significant=True ⇒ edge≠0` et signe cohérent
      (IC + win>base) ; test structurel adapté (garde-fou = significativité, pas signe).
- **Critère de succès** : sur Djokovic vs Federer (400 matchs, conditions J35),
      les edges significatifs augmentent strictement. ✅ *(1 → 2 ; pas d'aplatissement ;
      résidu structurel ±1-2 pts non significatif documenté. 189 tests)*

### J40 — Ancrage joueur→population : dé-biais structurel exact restauré (`engine.py`) ✅
- [x] Nouveau mode `shrink_mode="pop"` (défaut) : le joueur est ancré vers la
      POPULATION (`win`→`pop_win`, `base`→`pop_base`), population figée comme
      référence (`_EdgeShrinkage.resample_pop=False`). Un motif structurel donne
      `edge = 0` EXACTEMENT (garantie J16 restaurée), sans perdre la variance J39.
- [x] Refacto `_edge_and_shrink(mode, ...)` (les 2 modes) ; `bootstrap_edge_ci`
      gère le régime « population fixe ». Mode `self` (J39) conservé en option.
- [x] Tests : dé-biais exact `|edge|<1e-9` en pop, résidu non nul en self,
      garde-fou (non-significativité) intact dans les deux modes (190 tests).
- **Critère de succès** : sur Djokovic vs Federer (self vs pop côte à côte), pas
      de régression de significativité ni d'aplatissement. ✅ *(significatifs
      inchangés ; motif structurel synthétique −0.0163 → +0.000000)*

---

## Backlog (au-delà des Phases 1-3)

- [ ] **Pipeline Computer Vision (ADR-002, différé Phase 2/3)** : TrackNetV3 +
      homographie du court → (x, y) métriques, pour **valider** le VACC-résidu sur un
      échantillon ciblé (un match suffit). Hors chemin critique POC.
- [ ] **Phase 3 — Produit commercial** : ⚠️ licence MCP non-commerciale — sourcer
      des données utilisables commercialement (et tracking, conviction coach) avant vente.

---

## Journal des complétions

_(Les jalons cochés sont datés ici au fil de l'eau.)_

- 2026-06-26 — Phase 0 (J0→J5) clôturée ; `report.txt` et `TODO.md` créés.
- 2026-06-26 — **J6 complété** : profils situationnels agrégés (`player_policy.py`).
  Service par côté/balle + patterns d'échange avec effectifs ; 9 tests verts (79 au
  total) ; notebook `03_player_profiles.ipynb` exécutable. Squelettes `fit_policy`/
  `PlayerPolicy` conservés pour J7.
- 2026-06-26 — **J7 complété** : policy `π_p(a|s)` par behavioral cloning (`BCPolicy`,
  lissage vers population, `evaluate_player_policy`). Validée OOS : `π_p` bat la
  population pour tous les joueurs testés (service & échange). 7 tests verts (86 au
  total) ; notebook `03` étendu (sections 7→10).
- 2026-06-26 — Roadmap réorientée (ADR-001/002) : Shot_IQ/VACC sur MCP sans tracking ;
  J8 = `V(a|s)`, J9 = Shot_IQ, J10 = VACC résidu ; sourcing tracking → backlog CV.
- 2026-06-26 — **J8 complété** : modèle de valeur d'action `V(a|s)` (`action_value.py`,
  shrinkage + `cross_val_values` anti-fuite). Validé : V(service) cohérente, OOS calibré
  sans fuite (corr 0.22). 8 tests verts (94 au total).
- 2026-06-26 — **J9 complété** : Shot_IQ (`shot_quality.py` : `policy_support`,
  `shot_iq_from_models`, `compute_shot_iq` fold-wise). Branche π_p (J7) + V(a|s) (J8).
  Validé : Shot_IQ ≥ 0, 46% ≈ 0, pénalise les directions faibles (body 0.11). 4 tests
  verts (98 au total).
- 2026-06-26 — **J10 complété — Phase 1 COMPLÈTE** : VACC par résidu + décomposition
  (`add_decomposition`, identité à 5.5e-17) + analyse pression (`point_pressure`). Sous
  break point, l'exécution (VACC) se dégrade plus que la décision (Shot_IQ). 2 tests
  verts (100 au total) ; notebook `03` étendu (sections 11→13).
- 2026-06-26 — Cadrage Phase 2 (J11→J15) : PlayerModel, moteur matchup, rapport 3 blocs,
  visualisations, démo bout-en-bout.
- 2026-06-26 — **J11 complété** : `PlayerModel` + `MatchupReferences` (`player_model.py`).
  Tendances + prévisibilité + valeur service/retour + profil pression Shot_IQ/VACC
  (anti-fuite : valeur hors matchs du joueur). `build_shot_table` expose server/returner_name.
  3 tests verts (103 au total).
- 2026-06-26 — **J12 complété** : moteur matchup (`engine.py` : `build_matchup`,
  `find_exploitation_zones`/`find_risk_zones`, `_pressure_fragility`). Impact = freq × edge.
  Validé Alcaraz vs Djokovic (exploit = 2e service body ; risque = body). 6 tests verts (109 au total).
- 2026-06-26 — **J13 complété** : générateur de rapport 3 blocs (`report.py` : `generate_report`,
  `render_opponent_profile`/`render_exploitation`/`render_risks`). Markdown sourcé (métrique + n),
  ASCII-robuste. Validé Alcaraz vs Djokovic. 5 tests verts (114 au total).
- 2026-06-26 — **J14 complété** : visualisations (`viz/heatmaps.py`, `viz/charts.py` :
  heatmap service, force de retour, pression Shot_IQ/VACC, impact matchup, trajectoire).
  Figures matplotlib intégrables ; rendus PNG réels validés. 5 tests verts (119 au total).
- 2026-06-26 — **J15 complété — Phase 2 COMPLÈTE** : démo MVP bout-en-bout
  (`notebooks/04_matchup_report.ipynb`). Pipeline données → PlayerModel X/Y → moteur →
  rapport 3 blocs + 4 figures. Validé Djokovic vs Federer. Notebook exécutable (119 tests verts).
- 2026-06-30 — **J16 complété** : fix cellules dupliquées (clé de retour = contexte de
  service complet) + edge diff-in-diff vs population. Test régression. 121 tests verts.
- 2026-06-30 — **J17 complété** : axe offensif/défensif `off_def_band` ordinale (`encoder.py`).
  Validé réel (filet rare, Federer > Nadal). 124 tests verts.
- 2026-06-30 — **J18 complété** : taxonomie de palette (phase × compétence, `player_policy.py`).
  Validé attaquant filet vs fond. 126 tests verts.
- 2026-06-30 — **J19 complété** : contexte d'échange enrichi pour `V(a|s)` (`action_value.py`),
  sans nouvel estimateur. V_oos calibrée, corr 0.062. 128 tests verts.
- 2026-06-30 — **J20 complété** : séquences tactiques (`sequences.py` nouveau) — paires,
  Δv télescopique, point de vue de référence, décomposition Shot_IQ/VACC. 134 tests verts.
- 2026-06-30 — **J21 complété** : repli hiérarchique de contexte (réutilise `ActionValueModel`).
  135 tests verts.
- 2026-06-30 — **J22 complété** : détection hybride de patterns (catalogue + n-grammes,
  seuil plancher). Validé Federer. 137 tests verts.
- 2026-06-30 — **J23 complété** : moteur matchup généralisé (échange, symétrique) + seuil
  plancher. Validé Federer vs Nadal (sourcé, zéro doublon). 138 tests verts.
- 2026-06-30 — **J24 complété — Phase 3 COMPLÈTE** : rapport + visualisations enrichis
  (échange, off/déf, palette). Démo réelle Federer vs Nadal. 141 tests verts.
- 2026-07-02 — **J32 complété** : branchement de I(s) dans le pipeline (`importance.py`
  implémenté, `point_pressure` enrichi de `point_importance`). Seuil `is_high_importance`
  empirique (75e percentile), terciles Shot_IQ/VACC/SQ, source unique `markov.point_importance`
  (ADR-006). Symétrie + cohérence testées, vérifié sur match réel. 154 tests verts.
- 2026-07-02 — **J33 complété** : diagnostics de calibration de `V(a|s)`
  (`brier_score`, `reliability_table` dans `action_value.py`, hors-échantillon via
  `cross_val_values`, zéro nouveau risque de fuite). Réel (400 matchs) : service
  Brier=0.220, échange Brier=0.249 (proche baseline 0.25, cohérent J19) ; bien
  calibrés (`|gap|` max ≤ 0.011). 161 tests verts.
- 2026-07-02 — **J34 complété** : `wilson_interval(k, n, confidence)` dans
  `engine.py` (stdlib, sans nouvelle dépendance) ; IC affiché à côté de chaque
  `return_win_rate`/`return_baseline` et `value_win_rate`/`value_baseline` du
  rapport, `Matchup.confidence` propagé. Validé réel (Djokovic vs Federer, 1500
  matchs) : format inchangé, IC resserré avec `n`. 170 tests verts.
- 2026-07-02 — **J35 complété** : `bootstrap_edge_ci(...)` (bootstrap non
  paramétrique exact via Binomial) sur chaque `edge` ; rapport annote les edges
  non significatifs sans les filtrer. Réel (Djokovic vs Federer, 400 matchs) :
  18/19 assertions affichables requalifiées non significatives. 178 tests verts.
- 2026-07-02 — **J36 complété** : ADR-005 §3 — n≥30 garantit ±14.4 pts d'IC
  Wilson à 90% (pire cas p=0.5), sous la cible ±15 pts ; plancher conservé,
  nuance sur la composition d'incertitude de `edge` documentée. 180 tests verts.
- 2026-07-02 — **J37 complété — Phase 5 COMPLÈTE** : `calibrate_alpha_beta(...)`
  (grid-search × CV, Brier). Réel : Brier varie de <0.0001 pour alpha∈[10,320],
  gagnant instable selon la graine (bruit) -> `alpha=20, beta=50` conservés,
  désormais justifiés par la donnée. 183 tests verts.
- 2026-07-03 — **J39 complété** : variance de `edge` réduite par shrinkage avant
  bootstrap (`ActionValueModel.fit_cells` + `bootstrap_edge_ci(shrink=...)`,
  ADR-007 §1). Djokovic vs Federer (400 matchs, conditions J35) : edges
  significatifs **1 → 2**, sans aplatissement ; résidu structurel ±1-2 pts non
  significatif assumé et documenté. 189 tests verts.
- 2026-07-03 — **J40 complété** : ancrage joueur→population (`shrink_mode="pop"`,
  nouveau défaut) → dé-biais structurel EXACT restauré (motif structurel
  −0.0163 → +0.000000), sans perdre la variance J39 ni ajouter de signal
  (significatifs inchangés sur Djokovic vs Federer). Mode `self` (J39) conservé
  en option. Compromis : population traitée comme référence fixe dans le
  bootstrap (variance négligeable, taille 10-50× la cellule). 190 tests verts.
