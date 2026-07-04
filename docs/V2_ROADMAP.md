# V2 — Référence « joueur idéal » et matchup en deux étapes

> **Nouvelle version majeure du projet.** La V1 (J0→J40, 190 tests verts, Phases
> 0→3 + Phase 5 rigueur statistique) est **finalisée et gelée** : la V2 ne la
> modifie pas, elle s'ajoute par-dessus. Fondement conceptuel : `ADR-008`.
>
> Convention identique à la V1 : un jalon = une unité de travail atomique `J*`,
> avec critère de succès explicite et commit dédié. La numérotation V2 démarre à
> **J41** pour ne pas entrer en collision avec l'historique V1.
>
> **Règle d'or héritée d'ADR-008** : `π*` et la population sont précalculés une
> fois sur le pool complet et traités comme référence FIXE ; seuls X et Y sont
> estimés par matchup.

---

## Objectif de la V2

Passer d'un matchup en **confrontation directe** (X vs Y, V1) à un matchup en
**deux étapes** : (A) diagnostiquer la faille de chaque joueur **dans l'absolu**
par son écart à un joueur idéal `π*`, puis (B) croiser cette faille avec les
forces spécifiques de l'adversaire. La valeur ajoutée est le **diagnostic absolu**
— exploitable même hors matchup (fiche joueur autonome).

---

## Séquençage recommandé

Les jalons sont ordonnés pour que **chaque brique soit validée seule avant d'être
branchée** (même discipline qu'en V1). J41→J43 construisent et valident l'idéal
sans toucher au moteur ; J44→J45 branchent le matchup deux-étapes ; J46→J47
restituent et valident de bout en bout.

---

### J41 — Politique idéale `π*` (`src/models/ideal_player.py`, nouveau) ✅

Construire la référence `π*(a|s)` par-dessus `V(a|s)` existant, **sans nouvel
estimateur de valeur**.

- [x] `build_ideal_policy(action_value_model, references, tau)` : pour chaque
      contexte `s`, `π*(·|s) = softmax(V(a|s)/tau)` **restreint au support de
      population** observé dans `s`.
- [x] `tau` paramétrable ; défaut fini (idéal adouci, cf. ADR-008 §2.1 / §4).
- [x] Précalcul **une seule fois** sur le pool (comme `MatchupReferences`), objet
      sérialisable/réutilisable ; jamais recalculé par matchup.
- [x] Restriction stricte au support observé (aucune action jamais jouée dans `s`).
- [x] Tests : `π*` est une distribution valide (∑=1, ≥0) ; met plus de masse sur
      les actions à haute `V(a|s)` ; `tau→0` tend vers l'argmax, `tau` grand vers
      l'uniforme sur support ; support ⊆ support population.
- **Critère de succès** : `π*` interrogeable sur service et échange, réaliste
  (valeur moyenne dans l'enveloppe des politiques réelles, PAS le saut irréaliste
  du MDP dur — critère anti-Newton/Aslam, ADR-008 §6.1).

### J42 — Écart au joueur idéal `gap*` (`ideal_player.py`) ✅

- [x] `ideal_gap(player_policy, ideal_policy, action_value_model, context)` :
      `gap*_P(s) = V(π*|s) − V(π_P|s)`, par contexte.
- [x] Réutilise `π_p` (J7) et `V(a|s)` (J8/J19) ; anti-fuite préservée (X estimé
      hors ses propres matchs, comme V1).
- [x] Agrégation par contexte avec **plancher `n≥30`** et **repli hiérarchique**
      (ADR-005) — réutiliser le mécanisme existant, ne pas le réécrire.
- [x] Tests : `gap* ≥ 0` partout (non-circularité) ; `gap* = 0` quand `π_P` est
      déjà concentrée sur les actions de plus haute `V(a|s)` ; discrimine un
      joueur volontairement sous-optimal d'un joueur optimal (contrôle positif).
- **Critère de succès** : `gap*` calculé par joueur **seul** (sans adversaire),
  distribution sensée, réconcilie en moyenne avec le Shot_IQ par coup de la V1
  (test de cohérence descendante, ADR-008 §6.4).

### J43 — Fiche « failles absolues » d'un joueur (`ideal_player.py` + notebook) ✅

Livrable autonome, indépendant de tout matchup — utile en soi pour un coach.

- [x] `player_weakness_profile(player, ...)` : contextes triés par `gap*`
      décroissant, chacun avec `n`, IC bootstrap, et annotation
      robuste/à-confirmer. NB : `bootstrap_edge_ci` (J35) suppose des proportions
      binomiales ; `gap*` étant une moyenne de valeurs continues, on utilise le
      MÊME bootstrap percentile (Efron 1979) via `bootstrap_gap_ci` (correct
      statistiquement, documenté).
- [x] Notebook `05_ideal_player.ipynb` : `π*` + fiche failles d'un joueur réel
      (Federer), exécutable de bout en bout (validé par nbconvert).
- **Critère de succès** : pour un joueur réel (p. ex. Federer), liste sourcée de
  ses failles décisionnelles dans l'absolu, lisible sans référence à un adversaire.

### J44 — Étape A du moteur deux-étapes (`src/matchup/engine_v2.py`, nouveau) ✅

Ne pas modifier `engine.py` (V1 gelé) : nouveau module qui l'étend.

- [x] `diagnose_absolute(model_Y, ideal_refs, references)` : failles candidates de Y
      via `gap*_Y(s)` sur tous les contextes (service ET échange), filtrées par
      plancher + repli hiérarchique (`ideal_player.aggregate_gaps`, ADR-005). N'utilise
      que `model_Y.player` — aucun modèle X lu. Référence idéale figée `IdealReferences`
      (π* service + échange) précalculée une fois (`build_ideal_references`, ADR-008 §5).
      Anti-fuite : V(a|s) du gap entraîné hors des matchs de Y (patron `_pressure_profile`).
      IC bootstrap (`bootstrap_gap_ci`, J43) + statut robuste/à-confirmer par faille.
- [x] Tests (7, `tests/test_engine_v2.py`) : sur décisions synthétiques, la faille
      délibérément sous-optimale (service deuce→t, échange→bh_side) remonte en tête et
      est robuste ; anti-fuite (Y gagne tout sur la mauvaise direction sans effacer le
      gap) ; plancher/repli (contexte clairsemé `below_floor`, `context_level≠complet`) ;
      deux axes ; `diagnose_absolute` sans adversaire.
- **Critère de succès** : diagnostic absolu de Y produit **sans référence à X**. ✅
      *(Réel, échantillon 300 matchs : Federer → 8 failles (4 service + 4 échange),
      triées par gap, 7 robustes ; bande `filet` n=9 repliée niveau contexte, non
      robuste. 220 tests verts.)*

### J45 — Étape B : croisement faille × force (`engine_v2.py`) ✅

- [x] `confront_two_stage(model_X, model_Y, ideal_refs, references)` : pour chaque
      assertion V1, la FORCE de X dans le contexte symétrique est son `edge` V1
      (avantage défensif dé-biaisé) — REPRIS TEL QUEL (pas de recalcul) et croisé
      avec `gap*_Y(s)` de l'étape A via `_attach_gap` : `impact_v2 = gap*_Y(s) × edge`
      (combine « Y décide mal » ET « X sait punir », ADR-008 §2.3). Diagnostics
      absolus `fail_y`/`fail_x` portés en amont dans `MatchupV2`.
- [x] Dé-biais population + ancrage figé (J40) et bootstrap (J35) CONSERVÉS : l'edge
      V2 EST l'edge V1, donc `edge_significant` est propagé sans être recalculé ni
      assoupli. Un second drapeau `two_stage_robust = edge_significant ET gap* robuste`
      qualifie le levier à deux temps sans jamais réduire les constats V1.
- [x] Bloc 3 miroir (`gap*_X` × force de Y) ; `displayable_v2` (edge>0 ET gap*>0 ET
      hors plancher).
- [x] **Test comparatif V1↔V2** (réel, Djokovic vs Federer, 400 matchs) : V2 conserve
      EXACTEMENT les constats robustes de V1 sur les 4 blocs (exploit 1=1, risks 0=0,
      exploit_rally 1=1, risks_rally 0=0 ; toutes les lignes V1 préservées) — non-
      régression garantie par construction. Interprétation des divergences : `gap*`
      ne change pas la significativité mais RE-PONDÈRE l'impact (tri par `impact_v2`)
      et gate `two_stage_robust` ; une zone où X est fort mais où Y décide déjà bien
      (`gap*≈0`) est démotée (mécanisme couvert par test unitaire).
- **Critère de succès** : listes exploit/risques V2 chiffrées, sourcées, au moins
  aussi robustes que la V1, avec le diagnostic absolu explicite en amont. ✅
      *(5 tests J45, 225 verts ; `ad/2nd t` +10.4 pts significatif reste
      `two_stage_robust`, failles absolues de Federer `deuce/1st`/`neutre` robustes.)*

### J46 — Rapport deux-étapes (`src/matchup/report_v2.py`, nouveau) ✅

- [x] Bloc 1 enrichi d'une sous-section **« Failles absolues de Y »**
      (`render_absolute_weaknesses`, sortie J43/`fail_y`) AVANT les zones
      d'exploitation, contexte traduit (côté deuce/ad × 1er/2e), sourcée `n` + statut.
- [x] Blocs 2/3 : double justification par assertion — `gap*` (« décide sous l'optimal
      … vs le joueur idéal », n + statut) ET force (« X le retourne … avantage net »,
      IC Wilson + significativité). Bloc 3 miroir (`gap*_X` × force de Y) + pression.
- [x] Structure **constats robustes** (`two_stage_robust`) / **tendances à confirmer**
      dans chaque section ; `displayable_v2` n'affiche rien sous plancher ni sans levier.
      Couche descriptive Bloc 1 + formateurs de base RÉUTILISÉS de `report.py` (V1).
- [x] 5 tests (`tests/test_report_v2.py`) : traduction de contexte, failles absolues
      sourcées, faille lue AVANT le Bloc 2, double justification présente, groupe
      robuste/à-confirmer, message d'absence d'opportunité. 230 tests verts.
- **Critère de succès** : rapport où on lit d'abord la faille absolue de Y, puis
  pourquoi X est bien placé pour l'exploiter — chaque étape sourcée. ✅
      *(Réel, Djokovic vs Federer, 400 matchs : Bloc 1 liste les failles absolues de
      Federer (deuce/1er +2.4 pts, échange neutre +2.0 pts, robustes) ; Bloc 2 constat
      robuste = ad/2e T +10.4 pts, reste en « à confirmer » correctement annoté.)*

### J47 — Démo V2 bout-en-bout (`notebooks/06_matchup_v2.ipynb`) ✅

- [x] Pipeline complet : données → `build_ideal_references` (`π*` service + échange,
      précalculé une fois) → `build_player_model` X/Y → `confront_two_stage` →
      `render_report_v2`, sur un matchup réel (Djokovic vs Federer). Étape A affichée
      seule (failles absolues), puis étape B (croisement), puis rapport complet.
- [x] Comparaison côte à côte V1 vs V2 : table des constats robustes par bloc +
      section « ce que la 2e étape ajoute » (re-pondération par `gap*`, gate
      `two_stage_robust`) — la V2 ne perd aucun constat robuste.
- [x] Notebook exécutable de bout en bout (validé par nbconvert, 17 cellules,
      `EXIT: 0`) ; sortie clé « V2 >= V1 sur tous les blocs : True ».
- **Critère de succès (MVP V2)** : rapport pré-match deux-étapes complet pour un
  matchup réel, exécutable de bout en bout, comparé à la V1. ✅
      *(Réel, échantillon 1000 matchs : π* 4 contextes service / 19 échange ;
      Djokovic vs Federer ; V2 conserve tous les constats robustes de la V1.)*

---

> **V2 COMPLÈTE (J41→J47).** Le matchup en deux étapes est livré de bout en bout :
> `π*` / `gap*` (J41→J43), moteur deux-étapes `engine_v2` (J44→J45), rapport
> `report_v2` (J46), démo notebook (J47). 230 tests verts. Suite : backlog V2
> ci-dessous (idéal par archétype, vocabulaire coach) ou Phase 4 produit.

---

## Garde-fous transversaux (rappel ADR-008)

- **Idéal réaliste** : `π*` ancré sur `V(a|s)` **shrinké**, restreint au support de
  population, adouci par `τ` — jamais un argmax de comptages bruts (piège
  Newton/Aslam §5.5).
- **Référence figée** : `π*` et la population précalculés une fois, jamais
  ré-estimés par matchup (sinon on aggrave la variance d'`edge`, EDGE_RELIABILITY).
- **Même rigueur statistique que la V1** : plancher `n≥30`, repli hiérarchique,
  IC bootstrap, séparation robuste/à-confirmer. `gap*` n'échappe à aucun de ces
  filtres.

## Backlog V2 (au-delà de J47)

- [ ] **Idéal par archétype de style** : au lieu d'un `π*` unique de population,
      un idéal conditionné au style (gros serveur / contreur / attaquant filet),
      pour un benchmark plus juste. À n'ouvrir qu'après J47 stable (subdivise les
      cellules → surveiller l'effet sur la significativité, ADR-007 §3).
- [ ] **Vocabulaire coach (ex-J25→J31)** branché sur la sortie V2 (Wardlaw,
      6 situations ITF/PTR, First 4 Shots) — toujours après stabilité significative.
