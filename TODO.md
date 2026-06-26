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

### J8 — Sourcing et intégration de données de tracking
- [ ] Identifier une source de coordonnées (x, y) / zones d'atterrissage exploitable.
- [ ] Spécifier le schéma cible (zones §7 de CLAUDE.md) et la jointure avec MCP.
- [ ] Loader/encoder tracking → coordonnées métriques + zone précise.
- [ ] Vérification de cohérence (couverture, valeurs aberrantes, jointure).
- **Critère de succès** : un sous-ensemble de points enrichi de coordonnées de
      balle, chargeable et validé. *(Bloquant si aucune source dispo — à arbitrer.)*

### J9 — Estimation du découpage Shot_IQ / VACC
- [ ] Shot_IQ : `V(s | a_optimal) − V(s | a_chosen)` via contrefactuels d'action (`π_p`).
- [ ] VACC : qualité d'exécution (placement réel vs intention) à partir du tracking.
- [ ] Vérifier l'identité `SQ_t = Shot_IQ_t + VACC_t`.
- [ ] Notebook de démonstration sur un match réel.
- **Critère de succès** : décomposition SQ_t = Shot_IQ + VACC calculée et cohérente
      sur un match, distinguant décision et exécution.

---

## Backlog (au-delà de la Phase 1)

- [ ] **Phase 2 — MVP matchup** : moteur X vs Y (`src/matchup/engine.py`),
      générateur de rapport 3 blocs (`src/matchup/report.py`), visualisations
      (`src/viz/heatmaps.py`, `charts.py`).
- [ ] **Phase 3 — Produit commercial** : ⚠️ licence MCP non-commerciale — sourcer
      des données utilisables commercialement avant toute mise en vente.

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
