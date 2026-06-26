# CONTEXTE PROJET — Outil d'analyse tactique pré-match tennis

> **Ce fichier est le contexte de référence du projet. Il doit être lu en intégralité avant toute tâche de code.**
> Dernière mise à jour : juin 2026

---

## TÂCHE EN COURS — J0 : Setup données MCP

**Objectif** : Cloner le repo du Match Charting Project et vérifier que les données se chargent correctement.

### Ce que Claude Code doit faire maintenant

1. **Créer la structure de dossiers du projet** :
```
ten/
├── CLAUDE.md
├── .gitignore
├── requirements.txt
├── data/
│   ├── raw/                 ← données MCP brutes (gitignorées)
│   ├── processed/
│   └── features/
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py        ← SQUELETTE VIDE avec docstrings
│   │   ├── encoder.py       ← SQUELETTE VIDE avec docstrings
│   │   └── score_parser.py  ← SQUELETTE VIDE avec docstrings
│   ├── models/
│   │   ├── __init__.py
│   │   ├── markov.py        ← SQUELETTE VIDE avec docstrings
│   │   ├── importance.py    ← SQUELETTE VIDE avec docstrings
│   │   ├── shot_quality.py  ← SQUELETTE VIDE avec docstrings
│   │   └── player_policy.py ← SQUELETTE VIDE avec docstrings
│   ├── matchup/
│   │   ├── __init__.py
│   │   ├── engine.py        ← SQUELETTE VIDE avec docstrings
│   │   └── report.py        ← SQUELETTE VIDE avec docstrings
│   └── viz/
│       ├── __init__.py
│       ├── heatmaps.py      ← SQUELETTE VIDE avec docstrings
│       └── charts.py        ← SQUELETTE VIDE avec docstrings
├── notebooks/
│   ├── 00_data_exploration.ipynb
│   ├── 01_markov_model.ipynb
│   ├── 02_shot_quality.ipynb
│   └── 03_player_profiles.ipynb
└── tests/
    ├── __init__.py
    └── test_placeholder.py
```

2. **Cloner le repo MCP dans `data/raw/`** :
```bash
git clone https://github.com/JeffSackmann/tennis_MatchChartingProject data/raw/mcp
```
> ⚠️ Le MCP ne fournit plus de `charting-m-points.csv` unique : les points sont
> découpés par décennie (`charting-m-points-to-2009.csv`, `-2010s.csv`,
> `-2020s.csv`). `scripts/check_data.py` agrège ces fichiers automatiquement ; un
> `charting-m-points.csv` consolidé peut être généré localement par concaténation
> (même en-tête sur les 3 fichiers).

3. **Créer `requirements.txt`** avec les dépendances Phase 0 :
```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
xgboost>=2.0
matplotlib>=3.7
seaborn>=0.12
jupyter>=1.0
pytest>=7.0
```

4. **Créer `.gitignore`** :
```
data/raw/
.venv/
__pycache__/
*.pyc
.ipynb_checkpoints/
.vscode/
*.egg-info/
dist/
```

5. **Vérification finale** : écrire un script `scripts/check_data.py` qui charge les points hommes du MCP (fichier consolidé ou fichiers découpés par décennie) et affiche `.shape`, les 5 premières lignes, et la liste des colonnes. Lancer ce script pour confirmer que les données sont lisibles.

### Critère de succès J0
- Structure de dossiers créée ✓
- Points hommes MCP chargeables sans erreur ✓
- `python scripts/check_data.py` retourne un shape cohérent (≈ 1,28 M lignes × 14 colonnes brutes) ✓

> **Statut J0 (juin 2026)** : ✅ complété. Volume réel = 1 284 276 points hommes.
> Le schéma brut compte **14 colonnes** (et non ~25) : les colonnes dérivées
> (`isAce`, `rallyCount`, `isUnforced`...) ne sont plus pré-calculées et seront
> extraites en J1 à partir des codes `1st`/`2nd`. Voir §4.

### Règles pour les squelettes de fichiers
Chaque fichier `.py` squelette doit contenir :
- Un docstring de module décrivant son rôle dans le pipeline
- Les imports anticipés (pandas, numpy, etc.)
- Les signatures de fonctions principales avec leurs docstrings (arguments, returns, description)
- Le corps des fonctions avec `pass` ou `raise NotImplementedError`
- Aucune logique implémentée — ce sera fait dans les jalons suivants

---

## 1. VISION ET PROBLÈME À RÉSOUDRE

Le tennis professionnel est un sport de décision. Chaque point est une séquence de choix tactiques pris en fractions de seconde, face à un adversaire spécifique. La préparation pré-match repose aujourd'hui sur l'intuition des coachs et des statistiques descriptives qui disent *ce qui s'est passé*, pas *pourquoi* ni *dans quelle situation précise*.

**Ce projet construit un outil d'analyse pré-match** qui modélise les *patterns de décision situationnels* de chaque joueur professionnel : ce qu'il fait dans telle zone, à tel score, sous telle pression. Ces patterns sont confrontés au profil de l'adversaire pour générer un rapport tactique actionnable.

**Cible commerciale** : joueurs et coachs du top 50 ATP.

**Différenciation clé** par rapport aux outils existants (ATP Tennis IQ, TennisViz) : on ne mesure pas seulement la qualité physique du coup (vitesse, spin, profondeur), mais la **qualité de la décision** — sélection vs exécution. C'est la distinction Shot IQ vs VACC (voir section 5).

---

## 2. STRUCTURE DU RAPPORT PRÉ-MATCH (output produit)

Le livrable final pour chaque matchup X vs Y est structuré en trois blocs :

### Bloc 1 — Profil décisionnel de Y (l'adversaire)
- Tendances directionnelles de service par score et par côté (Déuce / Avantage)
- Patterns en échange depuis chaque zone du court
- Évolution des décisions sous pression (break points, fin de set, tie-break)
- Format : heatmaps + patterns textuels + clips vidéo associés (phases ultérieures)

### Bloc 2 — Zones d'exploitation
- Situations où les tendances de Y rencontrent les forces de X
- Chaque situation est quantifiée avec sa taille d'échantillon
- Exemples concrets et actionnables

### Bloc 3 — Risques à gérer
- Situations où X a des faiblesses décisionnelles ou d'exécution
- Ces faiblesses sont exposées par le style spécifique de Y

---

## 3. ROADMAP ET PHASE ACTUELLE

```
Phase 0 — POC validation métrique        ← PHASE ACTUELLE
Phase 1 — POC extraction et encodage
Phase 2 — MVP matchup
Phase 3 — Produit commercial
```

### Phase 0 (actuelle) — Objectif
**Valider que delta V prédit les issues de points hors-échantillon.**

- Données : Match Charting Project (Jeff Sackmann)
- Jalon : AUC / log-loss significativement meilleur qu'un baseline score-only
- Travail : implémenter V(s), calculer SQ_t, entraîner un modèle de prédiction d'issue de point

### Jalons Phase 0 dans l'ordre
| Jour | Tâche | Fichier principal | Statut |
|------|-------|-------------------|--------|
| J0 | Setup données MCP + structure projet | `scripts/check_data.py` | ✅ |
| J1 | Parser les données brutes MCP | `src/data/loader.py` | ✅ |
| J2 | Encoder le score en état de Markov | `src/data/score_parser.py` | ✅ |
| J3 | Implémenter V(s) et I(s) | `src/models/markov.py` | ✅ |
| J4 | Calculer SQ_t sur un match réel | `src/models/shot_quality.py` | ✅ |
| J5 | Validation POC (AUC vs baseline) | `notebooks/02_shot_quality.ipynb` | ✅ |

> **Statut J1 (juin 2026)** : ✅ complété.
> - `loader.py` : chargement robuste (fichier consolidé ou découpé), typage, séquences non nulles.
> - `encoder.py` : tokenizer `parse_sequence` (notation réelle MCP) + `classify_point`
>   (issue, vainqueur, indicateurs) + `derive_point_features` (reconstruit isAce, rallyCount,
>   isUnforced, Ret, isSvrWinner... absents du CSV brut) + `encode_rally` (format long par coup).
> - **Validation** : le vainqueur reconstruit reproduit `PtWinner` à **99,99 %** (200k points) ;
>   28 tests unitaires verts ; notebook `00_data_exploration.ipynb` exécutable de bout en bout.
> - ⚠️ Subtilité MCP intégrée : `#`/`@` collé au service (sans retour codé) = retour adverse
>   forcé/manqué → le **serveur gagne** (service gagnant `is_unret`), ≠ faute du serveur.

> **Statut J2 (juin 2026)** : ✅ complété.
> - `score_parser.py` : `is_tiebreak_point`, `parse_point_score`, `encode_state`, `encode_states`.
> - **État RELATIF AU SERVEUR** (imposé par `AD_IN`/`AD_OUT` et requis par le Markov J3) :
>   score de point, jeux et sets exposés du point de vue du serveur (+ champs absolus set1/set2/gm1/gm2).
>   `encode_state` fournit aussi `srv_pts`/`ret_pts` (entiers) pour le modèle de valeur.
> - Détection tie-break robuste (numérotation `Pts` prioritaire, contexte des jeux pour `0-0`/`15-15`) :
>   gère tie-breaks longs (`15-14`), super tie-breaks décisifs, et sets à avantages (6-6 = jeu normal).
> - **Validation** : 0 jeu normal avec token hors {0,15,30,40,AD}, 0 tie-break avec 30/40/AD (1,28 M points) ;
>   14 tests unitaires verts (42 au total).
> - ⚠️ Limite documentée : le seul 1er point (`0-0`) d'un super tie-break à jeux 0-0 est classé jeu normal.

> **Statut J3 (juin 2026)** : ✅ complété.
> - `markov.py` : solveur hiérarchique Point→Jeu→Set→Match évalué depuis un score quelconque.
>   `prob_win_game/set/match`, `compute_V` (P(perspective gagne le match)), `compute_I`.
> - V(s) = win probability MATCH (≠ docstring §5.4 « point » — corrigé selon `compute_V` et I(s)).
>   `compute_I` construit les états successeurs via `_advance` (cascade point→jeu→set, deuce, tie-break).
> - **Validations** : `prob_win_game(0.6)`=0.7357 (formule fermée Newton & Aslam) ; symétrie exacte
>   à 0.5 pour joueurs identiques (set & match BO3/BO5) ; monotonie ; BO5 amplifie le favori ;
>   V(0-0)=`prob_win_match` ; V perspectives 1+2 = 1 ; **cohérence V/I à 10⁻¹⁶** ;
>   I(break point) ≫ I(point banal). 15 tests (57 au total) verts ; notebook `01_markov_model` exécutable.
> - Hypothèses POC documentées : points iid | qui sert ; sets futurs = prob de set neutre (set en cours
>   = état partiel exact) ; sets à avantages approximés par tie-break au point d'égalité.

> **Statut J4 (juin 2026)** : ✅ complété.
> - `shot_quality.py` : `shot_quality`, `shot_iq`, `point_quality` (peak/discounted), `RallyValueModel`,
>   `point_value_trajectory`, `estimate_serve_return`, `compute_match_sq`.
> - **Modèle 2 niveaux** : `V_match(s)` (Markov J3) + `v_point(t)` = P(serveur gagne le point | échange
>   atteint t coups), estimé empiriquement (`RallyValueModel`). **SQ_t = I(s)·Δv_point**, attribué au
>   frappeur (positif = favorable au frappeur), saut terminal vers 0/1 au coup décisif.
> - **Validations** (match réel) : télescopage Σ Δv = issue−base à 10⁻¹⁷ ; winners SQ>0, fautes SQ<0 ;
>   |SQ| terminal ≫ non-terminal ; SQ cumulé du vainqueur > perdant. 13 tests (70 au total) verts ;
>   notebook `02_shot_quality` exécutable de bout en bout.
> - ⚠️ Phase 0 : `v_point` basé sur la position dans l'échange (pas de tracking) ; le découpage
>   Shot_IQ/VACC (contrefactuels d'action + coordonnées) est posé (`shot_iq`) mais non estimé (Phase 1+).

> **Statut J5 (juin 2026)** : ✅ complété — **Phase 0 validée**.
> - Validation hors-échantillon (split par match, 5649/1883 matchs) dans `notebooks/02_shot_quality.ipynb` :
>   prédiction de l'issue d'un point (le serveur gagne).
> - Résultats test : base-rate AUC 0.500 / logloss 0.652 ; **baseline score-only** AUC 0.534 / 0.650 ;
>   **modèle de valeur** (+taux service/retour par joueur, fondement de V) **AUC 0.635 / logloss 0.626**.
> - Gain AUC **+0.10**, log-loss **−0.024** → le jalon « AUC/log-loss significativement > baseline
>   score-only » est atteint. Lecture : le score seul ne prédit pas un point ; les probabilités
>   conditionnelles au service/retour (entrées de V) le font.
> - Anti-fuite : taux estimés sur le train uniquement (fallback global), aucun match partagé train/test.

### 🎯 Phase 0 (POC validation métrique) : COMPLÈTE (J0→J5)
Pipeline bout-en-bout opérationnel : données MCP → parsing/encodage → V(s)/I(s) Markov →
SQ_t shot quality → validation OOS. 70 tests verts, 3 notebooks exécutables.
Prochaine étape : **Phase 1 — extraction et encodage** (policies joueur `pi_p`, données tracking).

### Phase 1 — Extraction et encodage (EN COURS)
Jalons détaillés et suivi dans `TODO.md`. Objectif : passer du modèle de *valeur*
au modèle de *joueur* (policies `pi_p`), puis poser Shot_IQ/VACC avec tracking.

| Jour | Tâche | Fichier principal | Statut |
|------|-------|-------------------|--------|
| J6 | Profils situationnels agrégés (service par côté, patterns échange) | `src/models/player_policy.py` | ✅ |
| J7 | Policy `pi_p(a\|s)` par behavioral cloning | `src/models/player_policy.py` | ✅ |
| J8 | Modèle de valeur d'action `V(a\|s)` (anti-fuite, OOS) | `src/models/action_value.py` | ✅ |
| J9 | Shot_IQ = max sur support(`pi_p`) de `V(a\|s)` − `V(a_chosen\|s)` | `src/models/shot_quality.py` | ✅ |
| J10 | VACC par résidu + décomposition + analyse pression | `notebooks/` + `shot_quality.py` | ✅ |

> Réorientation J8→J10 conforme à **ADR-001 / ADR-002** (§12) : estimation Shot_IQ/VACC
> sur MCP seul, sans tracking (sourcing CV différé en backlog). Détail dans `TODO.md`.

> **Statut J8 (juin 2026)** : ✅ complété.
> - `action_value.py` : `ActionValueModel` (V(a|s) = P(le frappeur gagne le point | action,
>   contexte), shrinkage empirique cellule→contexte→global, valeurs ∈ [0,1]),
>   `attach_outcome`/`serve_value_events`/`rally_value_events`, `fit_action_value`,
>   `cross_val_values` (estimation HORS-ÉCHANTILLON par validation croisée par match).
> - **Anti-fuite** (ADR-001) : la valeur d'un point provient d'un modèle entraîné sur les
>   AUTRES matchs ; aucun point n'entre dans sa propre valeur d'action.
> - **Validation** (échantillon 1200 matchs) : V(service) tennistiquement cohérente —
>   1er service ≫ 2e (0.72 vs 0.51), T/wide (0.72–0.75) > body (0.63). OOS : V_oos ∈ [0.50,
>   0.75], moyenne = taux réel exact (calibré), corr(V_oos, issue) = 0.22 (faible → pas de
>   fuite). 8 tests verts (94 au total).
> - V(a|s) est une valeur de POPULATION ; le max sur le support de `π_p` (J7) donnera Shot_IQ (J9).

> **Statut J9 (juin 2026)** : ✅ complété.
> - `shot_quality.py` : `policy_support` (actions de π_p avec prob ≥ seuil, + action choisie),
>   `shot_iq_from_models` (`max_{a∈support} V(a|s) − V(a_chosen|s)`), `compute_shot_iq`
>   (calcul par coup, fold-wise par match).
> - **Sélection** (ADR-001) : le max ne porte QUE sur le support de π_p, jamais l'espace
>   théorique. **Non-circularité** : chosen ET alternatives évalués avec le MÊME modèle de
>   valeur de pli (entraîné hors du match) → Shot_IQ ≥ 0 garanti, sans fuite.
> - **Validation** (échantillon 1500 matchs, service) : Shot_IQ ≥ 0 partout ; 46% des coups
>   ≈ 0 (meilleur choix du répertoire) ; par direction deuce/1er, T=0.000 (optimal) <
>   wide=0.022 < body=0.110 — cohérent avec V(a|s). Nadal a le coût décisionnel-service le
>   plus élevé (0.020). 4 tests verts (98 au total).
> - Unité = points de probabilité de point (V). La réconciliation `SQ = Shot_IQ + VACC`
>   (résidu, échelle) est traitée en J10.

> **Statut J10 (juin 2026)** : ✅ complété — **Phase 1 terminée**.
> - `shot_quality.py` : `add_decomposition` (VACC = y − V_chosen ; SQ = y − V_best ;
>   identité `SQ = VACC − Shot_IQ_cost`), `point_pressure` (break point / tie-break /
>   forte pression depuis le score). Section J10 ajoutée au notebook `03`.
> - **Décomposition** : exacte au niveau d'une décision, en probabilité de point.
>   Identité `SQ = VACC − Shot_IQ_cost` vérifiée à **5.5e-17**.
> - **Analyse pression** (échantillon, service) : sous break point, le coût décisionnel
>   ne se dégrade pas (0.0116 vs 0.0135 — directions plus sûres) tandis que le résidu
>   d'exécution baisse (VACC 0.0275 vs 0.0336) → la pression frappe surtout l'EXÉCUTION.
>   2 tests verts (100 au total) ; notebook `03` exécutable de bout en bout (sections 11→13).
> - ⚠️ VACC = PROXY-RÉSIDU (ADR-001) : absorbe le bruit de V(a|s) et la difficulté
>   intrinsèque des points sous pression ; validation tracking différée (ADR-002, backlog).

### 🎯 Phase 1 (extraction et encodage) : COMPLÈTE (J6→J10)
Du modèle de valeur (Phase 0) au modèle de joueur : profils situationnels (J6),
policies `π_p` validées OOS (J7), valeur d'action `V(a|s)` anti-fuite (J8), Shot_IQ
décision (J9), VACC exécution + décomposition + pression (J10). 100 tests verts,
notebook `03` exécutable. Prochaine étape : **Phase 2 — MVP matchup** (moteur X vs Y,
générateur de rapport 3 blocs).

### Phase 2 — MVP matchup (À VENIR)
Jalons détaillés et suivi dans `TODO.md`. Objectif : produire pour un matchup X vs Y
le rapport pré-match 3 blocs (§2), fondé sur les briques Phase 1.

| Jour | Tâche | Fichier principal | Statut |
|------|-------|-------------------|--------|
| J11 | Modèle joueur agrégé `PlayerModel` (tendances, valeurs, Shot_IQ/VACC) | `src/models/player_model.py` | ✅ |
| J12 | Moteur matchup (zones d'exploitation, risques) | `src/matchup/engine.py` | ✅ |
| J13 | Générateur de rapport 3 blocs | `src/matchup/report.py` | ✅ |
| J14 | Visualisations (heatmaps service, patterns, pression) | `src/viz/heatmaps.py`, `charts.py` | ✅ |
| J15 | Démo matchup bout-en-bout (MVP) | `notebooks/04_matchup_report.ipynb` | ✅ |

> **Statut J11 (juin 2026)** : ✅ complété.
> - `player_model.py` : `MatchupReferences` + `build_references` (population : table de coups
>   avec issue, décisions de service, policy de population — calculées une fois), `PlayerModel`
>   + `build_player_model` (par joueur, à bas coût).
> - Agrégats par joueur : tendances de service (J6), `π_p` (J7), **prévisibilité** (entropie de
>   π_p par contexte), **valeur de service** par contexte, **force de retour** (P(gagne |
>   direction subie)), **profil pression** Shot_IQ/VACC (J9/J10) avec valeur d'action estimée
>   en EXCLUANT les matchs du joueur (anti-fuite).
> - `build_shot_table` (J6) expose désormais `server_name`/`returner_name` (pour la force de retour).
> - **Validation** (Djokovic) : retour body 48.8% > wide 38% > T 37% (profil de grand retourneur) ;
>   T = meilleure valeur de service ; SQ < 0 sous pression (exécution dégradée). 3 tests verts
>   (103 au total).

> **Statut J12 (juin 2026)** : ✅ complété.
> - `engine.py` : `build_matchup` (+ `find_exploitation_zones`/`find_risk_zones`) confronte deux
>   `PlayerModel`. `_confront` balaie TOUTES les directions jouées (≥ `min_freq`) ; impact =
>   fréquence × edge, edge = taux de retour adverse sur la direction − sa moyenne.
> - **Bloc 2** (exploit : Y sert, X retourne) ; **Bloc 3** (risque : X sert, Y retourne) ;
>   `_pressure_fragility` (dégradation décision/exécution de X) + capacité de retour de Y.
> - Chaque situation chiffrée + tailles d'échantillon, triée par impact.
> - **Validation** (Alcaraz vs Djokovic) : exploit n°1 = 2e service body de Djokovic (Alcaraz
>   le retourne 48.9% vs 40.8% de moyenne, edge +0.081) ; risque n°1 = services body d'Alcaraz
>   (Djokovic edge +0.091). Insights tennistiquement justes. 6 tests verts (109 au total).
> - ⚠️ Choix : une « tendance » est mesurée par la fréquence de direction (pas seulement le top) ;
>   l'opportunité vient d'un edge>0, pas de la simple prévisibilité.

> **Statut J13 (juin 2026)** : ✅ complété.
> - `report.py` : `generate_report`/`render_report` assemblent le rapport markdown 3 blocs ;
>   `render_opponent_profile` (Bloc 1 : service/retour/pression de Y), `render_exploitation`
>   (Bloc 2), `render_risks` (Bloc 3 + fragilité pression). Chaque assertion sourcée (métrique + n).
> - **Validation** (Alcaraz vs Djokovic) : rapport lisible — Bloc 2 « attaquer le 2e service
>   body de Djokovic (49% vs 41%, +8.1 pts, n=1009) » ; Bloc 3 « éviter de servir body
>   (Djokovic +9.1 pts) ». 5 tests verts (114 au total).
> - Sortie ASCII-robuste (pas d'emoji/flèches Unicode) pour tout consommateur.

> **Statut J14 (juin 2026)** : ✅ complété.
> - `viz/heatmaps.py` : `serve_direction_heatmap` (fréquences de direction par contexte
>   côté×balle). `viz/charts.py` : `return_strength_chart`, `pressure_chart` (Shot_IQ vs VACC,
>   normal vs pression), `matchup_impact_chart` (opportunités/risques), `plot_win_probability`.
> - Toutes retournent une `Figure` matplotlib (aucun affichage forcé), intégrables au rapport.
> - **Validation** : rendus PNG réels (Alcaraz vs Djokovic) — heatmap montre 1er service
>   wide/T (body 11%) vs 2e service body 34% (pattern réel). 5 tests verts headless (Agg),
>   119 au total.
> - ⚠️ Grille de zones de court fine (§7) non tracée : nécessite le tracking (backlog ADR-002).

> **Statut J15 (juin 2026)** : ✅ complété — **Phase 2 terminée**.
> - `notebooks/04_matchup_report.ipynb` : démo MVP bout-en-bout (données → `PlayerModel` X/Y
>   → moteur matchup → rapport 3 blocs + visuels), exécutable de bout en bout. X/Y choisis
>   parmi les joueurs à fort volume de l'échantillon (robustesse d'exécution).
> - **Validation** : Djokovic (X) vs Federer (Y) — exploit = 2e service body de Federer
>   (edge +0.084) ; risque = 2e service body de Djokovic (edge +0.054). Rapport + 4 figures rendus.

### 🎯 Phase 2 (MVP matchup) : COMPLÈTE (J11→J15)
Du modèle joueur (`PlayerModel`, J11) au rapport pré-match complet : moteur matchup
(J12), générateur de rapport 3 blocs (J13), visualisations (J14), démo bout-en-bout
(J15). 119 tests verts, notebook `04` exécutable. Pipeline produit opérationnel :
données → modèles X/Y → zones d'exploitation/risques → rapport sourcé + visuels.
Prochaine étape : **Phase 3 — Produit commercial** (sourcing données commerciales +
tracking, ADR-002 ; ⚠️ licence MCP non-commerciale, §10).

> **Statut J6 (juin 2026)** : ✅ complété.
> - `player_policy.py` : `attach_player_identity` (jointure métadonnées, dédoublonnage
>   `match_id`), `build_shot_table` (format long « un coup par ligne » avec frappeur,
>   rôle serveur/retourneur via parité de `shot_index`, côté de service via parité des
>   points joués), `serve_direction_profile` / `rally_direction_profile` (effectifs
>   `n`/`n_group` + `freq`), `PlayerProfile` + `build_profile`.
> - **Validation** (Federer) : ad-court 1er service 53% wide / 40% T ; revers 45% croisé /
>   34% centre / 21% décroisé — cohérent avec le jeu réel. 9 tests verts (79 au total) ;
>   notebook `03_player_profiles.ipynb` exécutable de bout en bout.
> - ⚠️ Limite Phase 1 (sans tracking) : direction visée connue, pas la zone d'origine ;
>   patterns d'échange approximés par la sélection type × direction. Squelettes
>   `fit_policy`/`PlayerPolicy` conservés pour J7.

> **Statut J7 (juin 2026)** : ✅ complété.
> - `player_policy.py` : `BCPolicy` (behavioral cloning, lissage de Dirichlet vers une
>   priori), `serve_decisions`/`rally_decisions` (paires contexte/action),
>   `fit_population_policy`, `fit_policy` (joueur lissé vers la population),
>   `evaluate_player_policy` (validation OOS, split par match).
> - **Lissage** : `pi_p(a|c) = (n_c^p(a) + alpha·p_pop(a|c)) / (N_c^p + alpha)` ;
>   `p_pop` lui-même lissé vers la marginale (Laplace) → probabilités > 0, log-loss définie.
> - **Validation OOS** (direction de service, split par match) : `pi_p` bat la policy de
>   population pour TOUS les joueurs à fort volume testés. Gain log-loss : Nadal +0.076,
>   Djokovic +0.031, Sinner +0.028, Hurkacz +0.021, Federer +0.010 ; en échange (direction
>   CD/revers) Nadal +0.094. Le critère « pi_p > baseline population OOS » est atteint.
> - 7 tests verts (86 au total) ; notebook `03_player_profiles.ipynb` étendu (sections 7→10),
>   exécutable de bout en bout.
> - ⚠️ Décisions modélisées = direction de service et direction des coups de fond ; l'espace
>   d'action (profondeur, type) et le contexte (pression, zone d'origine) s'enrichiront en J8+.

---

## 4. SOURCE DE DONNÉES — PHASE 0

### Match Charting Project (Jeff Sackmann)
- **GitHub** : `JeffSackmann/tennis_MatchChartingProject`
- **Volume** : 17 000+ matchs annotés coup par coup
- **Licence** : CC-BY-NC-SA (non-commercial — POC uniquement, ne pas utiliser pour vente)
- **Fichiers principaux** :
  - `charting-m-points-{to-2009,2010s,2020s}.csv` — points par point, hommes (découpés par décennie ; consolidables en `charting-m-points.csv`)
  - `charting-w-points-{to-2009,2010s,2020s}.csv` — points par point, femmes
  - `charting-m-matches.csv` — métadonnées des matchs, hommes
  - `charting-w-matches.csv` — métadonnées des matchs, femmes
  - `charting-m-stats-*.csv` — agrégats match-level
  - `data_dictionary.txt` — dictionnaire des codes de séquence

### Colonnes du fichier `-points-` (schéma brut réel : 14 colonnes)

| Colonne | Description |
|---------|-------------|
| `match_id` | Identifiant unique du match |
| `Pt` | Numéro du point dans le match (commence à 1) |
| `Set1 / Set2` | Sets gagnés par Player1 / Player2 jusqu'ici |
| `Gm1 / Gm2` | Jeux gagnés dans le set actuel |
| `Pts` | Score du jeu en cours (ex: "30-15") |
| `Gm#` | Numéro du jeu dans le set |
| `TbSet` | `1` si le set se décide au tie-break |
| `Svr` | `1` si Player1 sert, `2` sinon |
| `1st` | Séquence de codes décrivant le premier service + échange |
| `2nd` | Séquence de codes pour le deuxième service si applicable |
| `Notes` | Annotations libres du charter |
| `PtWinner` | `1` si Player1 gagne le point, `2` sinon |

### Colonnes dérivées (à CALCULER en J1, absentes du CSV brut)
Ces champs étaient documentés mais ne sont plus pré-calculés dans le MCP actuel.
Ils doivent être extraits en parsant les codes `1st`/`2nd` (`src/data/encoder.py`)
ou le score (`src/data/score_parser.py`) :

| Champ dérivé | Source |
|--------------|--------|
| `Ret` (retourneur) | déduit de `Svr` |
| `1stIn` (1er service entré) | présence/forme du code dans `1st` |
| `isAce`, `isDouble`, `isUnret` | codes d'issue de `1st`/`2nd` |
| `isRallyWinner`, `isForced`, `isUnforced` | codes d'issue (`#`, `x`, `@`) |
| `isSvrWinner` | `PtWinner` vs `Svr` |
| `rallyCount` | longueur de la séquence décodée |
| `TB?` (point en tie-break) | déduit du score / `TbSet` |

### Format des codes de séquence (colonnes `1st` et `2nd`)
Les colonnes `1st` et `2nd` contiennent des séquences brutes de codes. Exemples :
- `4` = ace côté T
- `6` = double faute
- `f28@f35n` = service entré + coup droit croisé + revers croisé + filet
- La notation complète est dans `data/raw/mcp/data_dictionary.txt`

**Codes de direction** (après le type de coup) :
- `1` = côté coup droit du frappeur
- `2` = centre
- `3` = côté revers du frappeur
- `4`, `5`, `6` = variantes profondes

**Codes de type de coup** :
- `f` = forehand (coup droit)
- `b` = backhand (revers)
- `r` = return
- `s` = serve
- `v` = volley
- `o` = overhead (smash)
- `u` = lob
- `z` = drop shot

**Codes d'issue** :
- `@` = erreur non-forcée
- `#` = winner
- `n` = filet
- `w` = out large
- `d` = out long
- `x` = erreur forcée

---

## 5. FONDATIONS SCIENTIFIQUES

### 5.1 Modèle de Markov — Newton & Aslam (2006)

Le score du match est modélisé comme une chaîne de Markov hiérarchique à 4 niveaux :
```
Point → Jeu → Set → Match
```

La win probability à chaque niveau est calculable analytiquement depuis `p_A` et `p_B` (probabilité de gagner un point sur service) :

```
P(gagner un jeu | p) → P(gagner un set | p) → P(gagner le match | p)
```

**Référence** : Newton, P.K. & Aslam, K. (2006). *Monte Carlo Tennis*. SIAM Review, 48(4), 722–742.

### 5.2 Non-iid et effets de pression — Klaassen & Magnus (2001)

Les points en tennis ne sont **ni indépendants ni identiquement distribués** (non-iid) :
- Gagner le point précédent a un effet positif sur le suivant (momentum)
- Aux points *importants*, le serveur a plus de difficultés

**L'importance d'un point** `I(s)` :
```
I(s) = P(gagner le match | gagner le point t) - P(gagner le match | perdre le point t)
```

**Référence** : Klaassen, F.J.G.M. & Magnus, J.R. (2001). *Are Points in Tennis iid?* JASA 96(454).

### 5.3 Distinction Sélection vs Exécution — Chan & Fearing et al. (2021)

**C'est la valeur ajoutée différenciante du projet.**

```
SQ_t = Shot_IQ_t + VACC_t
```

- **Shot_IQ_t** : qualité de la décision tactique
  ```
  Shot_IQ_t = V(s | a_optimal) - V(s | a_chosen)
  ```
- **VACC_t** : qualité de l'exécution (placement réel vs intention)

**Référence** : Chan, T.C.Y., Fearing, D., Fernandes, C. & Kovalchik, S. (2021). arXiv:2110.01527.

### 5.4 Métriques dérivées — Formules de référence

```python
# Win Probability
V(s) = P(gagner le point | état courant s)

# Shot Quality
SQ_t = V(s_{t+1}) - V(s_t)

# Point Quality
PQ = max_t V(s_t) - V(s_0)           # pic de domination
  OU Σ_t γ^(T-t) × SQ_t              # somme pondérée

# Profil décisionnel du joueur
π_p(a_t | s_t) = P(joueur p choisit action a dans situation s)
# Estimé par behavioral cloning sur l'historique du joueur
```

---

## 6. ARCHITECTURE DU SYSTÈME

```
┌─────────────────────────────────────────────────────────────┐
│                     PIPELINE DE DONNÉES                       │
│  Données brutes MCP → Standardisation → Encodage situationnel│
│  (score, zone, type, direction, importance du point)          │
└─────────────────────────┬───────────────────────────────────┘
                          │
           ┌──────────────▼──────────────┐
           │       MODÈLE DE VALEUR       │
           │  V(s) = P(gagner | état s)   │
           │  Chaîne de Markov            │
           └──────────────┬──────────────┘
                          │
      ┌───────────────────┴──────────────────┐
      ▼                                       ▼
┌──────────────────┐               ┌──────────────────┐
│  MODÈLE JOUEUR X │               │  MODÈLE JOUEUR Y │
│  π_X(a_t | s_t)  │               │  π_Y(a_t | s_t)  │
└────────┬─────────┘               └────────┬─────────┘
         └──────────────┬───────────────────┘
                        ▼
              ┌──────────────────┐
              │  MOTEUR MATCHUP  │
              └────────┬─────────┘
                       ▼
         ┌─────────────────────────┐
         │   GÉNÉRATEUR RAPPORT    │
         │  Blocs 1, 2, 3          │
         └─────────────────────────┘
```

---

## 7. GRILLE TACTIQUE DU COURT

```
Origine : Centre géométrique du court
Axe x   : Largeur (positif = côté déuce pour droitier)
Axe y   : Longueur (positif = fond de court du joueur frappeur)
```

### Zones de jeu (17 zones par demi-court)

| Profondeur | Z1 (CD large) | Z2 (CD mil.) | Z3 (Centre) | Z4 (Rv mil.) | Z5 (Rv large) |
|-----------|--------------|-------------|------------|-------------|--------------|
| **D+** (montée) | 1+ | 2+ | 3+ | 4+ | 5+ |
| **D1** (< 6.4m filet) | 11 | 12 | 13 | 14 | 15 |
| **D2** (milieu) | 21 | 22 | 23 | 24 | 25 |
| **D3** (< 1m fond) | 31 | 32 | 33 | 34 | 35 |
| **D0** (derrière fond) | 01 | 02 | 03 | 04 | 05 |

### Zones de service

| Côté | T (centre) | B (corps) | W (large) |
|------|-----------|----------|----------|
| Déuce | T_D | B_D | W_D |
| Avantage | T_A | B_A | W_A |

---

## 8. DONNÉES DISPONIBLES PAR PHASE

### Phase 0 — MCP (disponible maintenant)
✅ Type de coup (partiel via codes)
✅ Direction du coup
✅ Profondeur (zones grossières)
✅ Issue du coup (ace, winner, faute forcée/non-forcée, double faute)
✅ Score complet (Set, Jeu, Point, Déuce/Avantage, TB)
✅ Serveur / Retourneur
✅ Longueur de l'échange (rallyCount)
✅ Serve & volley flag

### Phase 1-2 — Données tracking (à sourcer)
⏳ Position joueurs en coordonnées métriques (x, y)
⏳ Zone d'atterrissage précise de la balle
⏳ Vitesse de balle

### Non faisable actuellement
❌ Spin (rpm + axe)
❌ Vitesse 3D précise depuis broadcast
❌ Données biomécaniques

---

## 9. CONVENTIONS DE CODE

### Langue
- **Commentaires** : français
- **Noms de variables / fonctions** : anglais
- **Métriques** : notation du projet (V, SQ, PQ, Shot_IQ, VACC, pi_p)

### Nommage
```python
# Bon
win_probability = compute_V(state)
shot_quality = delta_V(state_before, state_after)
player_policy = pi_p(player_id, state)

# Mauvais
wp = calc(s)
sq = dv(s1, s2)
```

### Structure des états
```python
state = {
    "set1": int,          # sets gagnés par Player1
    "set2": int,          # sets gagnés par Player2
    "gm1": int,           # jeux gagnés dans le set actuel
    "gm2": int,
    "pts": str,           # "30-15", "Deuce", "Ad-40"
    "server": int,        # 1 ou 2
    "is_tiebreak": bool,
    "rally_index": int,   # numéro du coup (0 = service)
    "phase": str,         # "serve", "return", "rally"
    # Optionnel :
    "zone_striker": str,
    "zone_opponent": str,
    "shot_type": str,     # f, b, r, s, v, o, u, z
}
```

### Structure d'une action
```python
action = {
    "shot_type": str,     # f, b, r, s, v, o, u, z
    "direction": int,     # 1 (CD), 2 (centre), 3 (revers)
    "depth": str,         # D1, D2, D3
    "target_zone": str,
}
```

---

## 10. POINTS D'ATTENTION CRITIQUES

- **Licence CC-BY-NC-SA** : données MCP non-commerciales. Ne jamais utiliser pour vente.
- **Player1 = premier serveur** : toujours celui qui a servi en premier, pas forcément le gagnant.
- **Codes de séquence** : colonnes `1st` et `2nd` complexes — lire `data/raw/mcp/data_dictionary.txt` avant parsing.
- **Données manquantes** : toujours vérifier `pd.isnull()` avant agrégation.
- **Biais MCP** : biais vers grands tournois et joueurs populaires (annotations volontaires).
- **Score Deuce** : gérer correctement Deuce / Ad-In / Ad-Out dans le modèle de Markov.

---

## 11. RÉFÉRENCES SCIENTIFIQUES

| Référence | Usage |
|-----------|-------|
| Newton & Aslam (2006). *Monte Carlo Tennis.* SIAM Review 48(4). | V(s), chaîne de Markov |
| Klaassen & Magnus (2001). *Are Points in Tennis iid?* JASA 96(454). | I(s), effets de pression |
| Chan, Fearing, Fernandes & Kovalchik (2021). arXiv:2110.01527. | Shot IQ vs VACC |
| Kovalchik et al. (2020). *Space-Time VON CRAMM.* Zelus Analytics. | SQ_t, trajectoires |
| Sackmann, J. *Match Charting Project.* github.com/JeffSackmann | Source données Phase 0 |

---

## 12. DÉCISIONS D'ARCHITECTURE (ADR)

> Cette section enregistre les décisions structurantes du projet et leur
> justification. Elle complète la roadmap sans la remplacer : les jalons
> opérationnels (J8, J9...) restent décrits dans `TODO.md`.

### ADR-001 — Shot_IQ / VACC estimés sur MCP, sans tracking (juin 2026)

**Statut** : ACCEPTÉE. S'applique à Phase 1 (J8, J9) et conditionne Phase 0→2.

**Contexte.** Le découpage `SQ_t = Shot_IQ_t + VACC_t` (§5.3) supposait initialement
deux sources : `π_p` pour la décision (acquis en J7) et des coordonnées de balle
(x, y) + cinématique (vitesse, angle, hauteur au filet) pour l'exécution. La question
posée en J8 était : comment obtenir ces coordonnées, et à quel volume ?

**Décision.** Le POC et la Phase 1 reposent **exclusivement sur le MCP**. Aucune
dépendance au tracking n'est introduite. Concrètement :

- **Shot_IQ (décision)** est estimé sur le volume MCP complet (~1,28 M points) :
  `Shot_IQ_t = max_{a ∈ support(π_p)} V(a|s) − V(a_chosen|s)`, où `V(a|s)` est une
  valeur d'action empirique (Δv_point conditionnel au contexte) et le max est
  restreint aux actions plausibles selon `π_p` (J7). Ne requiert aucun tracking.
- **VACC (exécution)** est estimé **par résidu** : `VACC_t = SQ_t − Shot_IQ_t`.
  Le résidu capture, par construction, ce que la décision n'explique pas — un proxy
  de la qualité d'exécution, suffisant pour démontrer la séparation décision/exécution
  qui est la contribution primaire du projet (ΔShotIQ).

**Justification.**
1. La contribution scientifique différenciante porte sur la **décision** (Shot_IQ),
   entièrement mesurable sur MCP. Le tracking n'alimenterait que la branche VACC,
   secondaire pour le POC.
2. Aucune source libre de coordonnées (x, y) à grande échelle n'existe (Hawk-Eye /
   données ATP propriétaires). Le tracking par vision ne produirait jamais un volume
   comparable au MCP.
3. L'annotation manuelle de coordonnées n'est pas viable en volume pour un projet
   solo (ordre de grandeur : plusieurs jours par match, données bruitées).
4. La thèse « séparer dégradation de décision et dégradation d'exécution sous
   pression » se démontre via le comportement comparé de Shot_IQ et du résidu ; le
   tracking *valide/affine* le résidu, il ne le *prouve* pas → postérieur au POC.

**Limite assumée.** Le VACC-résidu absorbe aussi le bruit d'estimation de `V(a|s)`
et la granularité grossière de l'espace d'action MCP. Ce n'est donc pas un VACC
« propre » mais un proxy, à présenter explicitement comme tel dans tout travail
scientifique. Deux pièges à neutraliser dans l'implémentation de `V(a|s)` :
- **Fuite** : l'issue du coup ne doit pas entrer dans la valeur de l'action (sinon
  Shot_IQ devient circulaire) → estimation hors-échantillon / CV par match.
- **Sélection** : le max ne se prend que sur le support de `π_p`, jamais sur tout
  l'espace d'action théorique (sinon comparaison à des coups jamais joués).

**Conséquence sur §8.** Les items « Phase 1-2 — Données tracking » (coordonnées x/y,
zone d'atterrissage précise, vitesse) ne sont PLUS des prérequis de Phase 1. Ils
relèvent désormais du backlog de validation externe (voir ADR-002).

### ADR-002 — Pipeline Computer Vision : différé, gardé en backlog produit (juin 2026)

**Statut** : ACCEPTÉE (différé). Réévaluation prévue en Phase 2/3.

**Décision.** Un pipeline de tracking de balle par vision est **explicitement conservé
au backlog**, hors du chemin critique POC. Architecture cible documentée pour le jour
où il sera activé :
- **TrackNetV3** (poids pré-entraînés tennis) — détection de la balle frame par frame.
- **Homographie du court** — détection des lignes/coins → projection pixels → mètres,
  donnant (x, y) au sol, direction, profondeur, angle réel. Recalage par plan de caméra.
- **Vitesse** = Δposition_métrique / Δt (fps connu). **Hauteur au filet / z** : non
  résoluble en monovue broadcast (nécessiterait 2e vue ou hypothèse balistique fragile)
  → marquée non disponible en première version.
- **Jointure MCP** : alignement coup-à-coup vidéo ↔ charting MCP du même match.

**Rôle attendu.** Validation externe du VACC-résidu (ADR-001) sur un échantillon
ciblé (ex. une finale Roland Garros) : vérifier que le résidu corrèle avec un VACC
mesuré (placement réel vs intention). Un seul match suffit pour cette corrélation ;
aucun volume requis.

**Justification du report.** Construire l'outil de validation avant d'avoir la chose
à valider inverserait l'ordre logique. Le CV est un chantier d'ingénierie vidéo à
part entière (segmentation des plans, trajectoires trouées, détection de rebond) au
retour scientifique faible tant que le POC n'est pas établi.

**Note produit.** À terme, le tracking est jugé **nécessaire à la conviction
commerciale** (un coach attend des trajectoires/zones visibles, pas seulement des
métriques agrégées). Il est donc un prérequis probable de Phase 3 (produit
commercial), pas du POC scientifique. À rapprocher de la contrainte licence : la
Phase 3 impose de toute façon de sourcer des données utilisables commercialement
(le MCP est CC-BY-NC-SA, §10), arbitrage à mener conjointement.
