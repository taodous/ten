# TODO — Prochaines étapes

> Liste vivante des prochains jalons. Je coche les cases au fur et à mesure que
> les actions sont complétées. Convention identique à la Phase 0 (un jalon = un
> jour de travail `J*`, avec critère de succès explicite).
>
> **Statut Phase 0 : ✅ COMPLÈTE (J0→J5).** Voir `report.txt` et `CLAUDE.md`.
> **Phase en cours : Phase 1 — Extraction et encodage.**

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

### J8 — Modèle de valeur d'action `V(a|s)` (anti-fuite) — `src/models/action_value.py`
Fondation de Shot_IQ : la valeur empirique d'une action dans un contexte.
- [ ] Définir `V(a|s)` = valeur d'une action `a` (direction) dans un contexte `s`
      (côté/balle service, type de coup, …), mesurée en Δv_point conditionnel.
- [ ] **Anti-fuite** : l'issue du coup n'entre PAS dans `V(a|s)` → estimation
      hors-échantillon / validation croisée par match.
- [ ] Repli sur la population pour les contextes rares (cohérent avec `π_p`).
- [ ] Tests unitaires (pas de fuite, valeurs bornées, sanity directionnelle).
- **Critère de succès** : `V(a|s)` estimé OOS sans fuite, valeurs d'action
      cohérentes (les directions à forte valeur sont plausibles tennistiquement).

### J9 — Shot_IQ (qualité de décision) — `src/models/shot_quality.py`
- [ ] `Shot_IQ_t = max_{a ∈ support(π_p)} V(a|s) − V(a_chosen|s)`.
- [ ] **Sélection** : le max se prend UNIQUEMENT sur le support de `π_p` (J7),
      jamais sur tout l'espace d'action théorique.
- [ ] Brancher `π_p` (J7) + `V(a|s)` (J8) ; attribuer Shot_IQ au frappeur.
- [ ] Tests unitaires (non-circularité, signe/cohérence : a_chosen optimal → 0).
- **Critère de succès** : Shot_IQ calculé par coup, non circulaire, distribution
      sensée (coups « évidents » ≈ 0, choix sous-optimaux pénalisés).

### J10 — VACC par résidu + décomposition + analyse pression — notebook + `shot_quality.py`
- [ ] `VACC_t = SQ_t − Shot_IQ_t` (résidu) ; vérifier l'identité `SQ = Shot_IQ + VACC`.
- [ ] Analyser le comportement de Shot_IQ vs VACC **sous pression** (break points,
      fin de set, tie-break) — la thèse différenciante (dégradation décision vs exécution).
- [ ] Notebook de démonstration sur un match / un joueur réel.
- [ ] Présenter explicitement le VACC comme **proxy-résidu** (limite assumée, ADR-001).
- **Critère de succès** : décomposition cohérente + mise en évidence (ou réfutation
      argumentée) d'un effet pression distinct sur décision et exécution.

---

## Backlog (au-delà de la Phase 1)

- [ ] **Pipeline Computer Vision (ADR-002, différé Phase 2/3)** : TrackNetV3 +
      homographie du court → (x, y) métriques, pour **valider** le VACC-résidu sur un
      échantillon ciblé (un match suffit). Hors chemin critique POC.
- [ ] **Phase 2 — MVP matchup** : moteur X vs Y (`src/matchup/engine.py`),
      générateur de rapport 3 blocs (`src/matchup/report.py`), visualisations
      (`src/viz/heatmaps.py`, `charts.py`).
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
