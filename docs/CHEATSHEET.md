# CHEAT SHEET — variables, formules et bases scientifiques

> Référence rapide de toutes les variables/métriques calculées par `ten`, avec
> leur formule exacte, leur sens tennistique, où elles vivent dans le code, et
> la base scientifique qui les justifie. Voir `docs/SCIENCE.md` pour le détail
> des références et `docs/COACHING_VOCABULARY.md` pour leur traduction en
> vocabulaire coach.

---

## 1. Couche Markov — valeur et importance du score

| Variable | Formule | Sens | Code | Base scientifique |
|---|---|---|---|---|
| `p` (proba de point sur service) | estimé empiriquement par joueur (`estimate_serve_return`) | probabilité qu'un joueur gagne un point sur SON service | `shot_quality.estimate_serve_return` | Newton & Aslam (2006) |
| `prob_win_game(p)` | récurrence P(jeu \| score, p), fermée en deuce : `p²/(p²+q²)` | probabilité de gagner un jeu de service | `markov.py` (`_game_win_prob`) | Newton & Aslam (2006) |
| `V(s)` | P(gagner le MATCH \| état de score courant s), chaîne Point→Jeu→Set→Match | "si le match s'arrêtait aux probas de service actuelles, qui gagnerait" | `markov.py` | Newton & Aslam (2006) |
| `I(s)` | `P(gagner le match \| gagner le point t) − P(gagner le match \| perdre le point t)` | importance théorique d'un point (poids de l'enjeu) | `markov.py` (formule) / **`importance.py` = SQUELETTE non implémenté** | Klaassen & Magnus (2001) |
| `high_pressure` (utilisé en pratique) | `break_point OR is_tiebreak`, dérivé du score relatif au serveur | proxy binaire de pression RÉELLEMENT utilisé dans le pipeline (pas `I(s)` continu) | `shot_quality.point_pressure` | Klaassen & Magnus (2001), simplifié |

**Point d'attention.** `importance.py` (`tag_pressure_points`, `pressure_effect`)
est un **squelette non implémenté** (`raise NotImplementedError`). Le pipeline
réel utilise à la place `point_pressure()` (un booléen break-point/tie-break),
plus simple que le `I(s)` continu défini dans `SCIENCE.md`. Ce n'est pas un bug,
mais un écart entre la formule documentée et le code réellement exécuté —
à clarifier dans la documentation (soit brancher `I(s)` continu, soit
officialiser le proxy binaire comme le choix retenu).

---

## 2. Décomposition décision / exécution (Shot_IQ / VACC)

| Variable | Formule | Sens | Code | Base scientifique |
|---|---|---|---|---|
| `SQ_t` (Shot Quality) | `V(s_{t+1}) − V(s_t)` (variation de win probability attribuée au coup) | valeur ajoutée brute d'un coup | `shot_quality.shot_quality` | Chan et al. (2021), Kovalchik VON CRAMM (2020) |
| `V(a\|s)` | shrinkage empirique cellule→contexte→global (voir §3) | valeur espérée de jouer l'action `a` dans le contexte `s` | `action_value.ActionValueModel` | Chan et al. (2021), fondation de Shot_IQ |
| `Shot_IQ_t` (coût décisionnel) | `max_{a ∈ support(π_p)} V(a\|s) − V(a_chosen\|s)` ≥ 0 | combien de valeur est perdue par le CHOIX (pas l'exécution) | `shot_quality.shot_iq_from_models` / `compute_shot_iq` | Chan et al. (2021) ; ADR-001 |
| `VACC_t` | `y − V_chosen(s)` (résidu, y = issue du point ∈ {0,1}) | qualité de l'EXÉCUTION, estimée par résidu (proxy, pas de tracking) | `shot_quality.add_decomposition` | ADR-001/002 (proxy assumé) |
| Identité de décomposition | `SQ_t = VACC_t − Shot_IQ_cost_t` | vérifie que décision + exécution expliquent exactement l'issue | `add_decomposition` (vérifié à 5.5e-17) | Chan et al. (2021) |
| `policy_support(π_p, s)` | actions avec `P_π(a\|s) ≥ 0.05` (seuil `SUPPORT_THRESHOLD`) | on ne compare le choix qu'aux actions RÉALISTES du joueur, pas à l'espace théorique complet | `shot_quality.policy_support` | ADR-001 (piège de sélection) |
| Anti-fuite (`cross_val_values`, `compute_shot_iq`) | `V(a\|s)` ré-estimée par pli, en excluant le match courant (5 plis) | empêche l'issue du coup d'entrer dans sa propre valeur | `action_value.cross_val_values`, `compute_shot_iq` | ADR-001 (piège de fuite) |

---

## 3. Politique décisionnelle π_p et valeur d'action V(a\|s)

| Variable | Formule | Sens | Code | Base scientifique |
|---|---|---|---|---|
| `π_p(a\|s)` | fréquence empirique lissée vers la policy de population (Dirichlet) | probabilité qu'un joueur `p` choisisse l'action `a` dans le contexte `s` | `player_policy.BCPolicy` | Behavioral cloning, standard en modélisation de politique |
| `alpha` (lissage π_p) | force de traction vers la policy de population dans les contextes rares | évite le sur-ajustement sur peu d'observations | `player_policy.fit_policy` | — |
| `V(a\|s)` (shrinkage à 2 niveaux) | `m_c = (Σ_c y + β·g)/(N_c+β)` puis `V(a\|c) = (Σ_{c,a} y + α·m_c)/(N_{c,a}+α)` | valeur d'action régularisée : cellule rare → tirée vers son contexte → tiré vers la moyenne globale `g` | `action_value.ActionValueModel` | shrinkage empirique bayésien classique |
| `alpha=20, beta=50` (défauts) | forces de shrinkage cellule→contexte et contexte→global | calibrées empiriquement (à documenter/valider — pas sourcées dans un papier tennis spécifique) | `action_value.ActionValueModel.__init__` | choix d'ingénierie, non sourcé académiquement |
| `entropy` (prévisibilité) | Entropie de Shannon `-Σ p·log2(p)` de la distribution de direction | 0 = parfaitement prévisible ; plus haut = plus varié (max log2(3)≈1.58 pour 3 directions) | `player_model._entropy` | théorie de l'information, standard |
| `_predictability_label` | seuils `<1.0` prévisible, `<1.4` modérée, sinon variée | traduction de l'entropie en langage rapport | `report._predictability_label` | seuils empiriques du projet, non sourcés externellement |

---

## 4. Taxonomies tactiques (Phase 3 — J17/J18)

| Variable | Formule / règle | Sens | Code | Base scientifique / coach |
|---|---|---|---|---|
| `off_def_band` | priorité : marqueur de position explicite (filet/approche/baseline) > famille de coup (volée/lob) > profondeur du coup PRÉCÉDENT reçu | bande ordinale de position de contact : `repousse < neutre < dans_le_court < filet` | `encoder.classify_off_def_band` | proxy MCP-only ; validé conceptuellement par Kovalchik & Reid (2018), cf. `docs/SCIENCE.md` |
| `game_phase` | fonction de `off_def_band` + `position` + index du coup (0=service, 1=retour) | phase tactique du point : service / retour / construction / transition / filet / défense | `player_policy._game_phase` | mapping vers les "6 game situations" ITF/PTR, cf. `docs/COACHING_VOCABULARY.md` §3 |
| `skill_type` | fonction du `shot_type` MCP + contexte (approche, filet adverse précédent) | compétence sollicitée : cd_fond, revers_fond, slice, volée, smash, amorti, lob, approche, passing | `player_policy._skill_type` | vocabulaire de coaching standard |
| `direction` échange | direction codée par le MCP relative au frappeur (`fh_side`/`middle`/`bh_side`) | **actuellement** un jargon technique ; recommandé : recalculer croisé/ligne/décroisé (Wardlaw) | `player_policy.rally_direction_profile` | à reclasser — voir `docs/COACHING_VOCABULARY.md` §1 (jalon J25) |

---

## 5. Séquences tactiques (Phase 3 — J20/J21/J22)

| Variable | Formule | Sens | Code | Base scientifique |
|---|---|---|---|---|
| `dv` (Δv télescopique) | `sq_point` par coup, réutilise `compute_match_sq` ; télescope à `y − V(s_0)` sur le point | valeur de chaque coup dans la trajectoire du point | `sequences.shot_value_table` | Newton & Aslam (2006) + Chan et al. (2021) |
| paire de séquence | (coup_t du joueur de référence → coup_t+1 de l'adversaire) | unité atomique d'analyse tactique — pas le coup isolé (trop bruité) | `sequences.extract_pairs` | ADR-004 §3 ; cf. littérature sur l'unité "first offensive shot"/dyad en sports de raquette (tennis de table, Fuchs & Lames) |
| `seq_value` | `dv_1 + dv_2` (somme orientée vers le joueur de référence) | valeur nette de la paire pour le joueur de référence | `sequences.extract_pairs` | — |
| `hierarchical_sequence_value` | niveau retenu = le plus fin dont `n ≥ threshold` parmi {complet, contexte, global} ; valeur lue via `ActionValueModel` au niveau retenu | repli hiérarchique : ne jette jamais une séquence rare, la remonte à un contexte plus large | `sequences.hierarchical_sequence_value` | ADR-005 §1 |
| `context_level` | `"complet"` / `"contexte"` / `"global"` | transparence : à quel niveau de généralité la valeur affichée a été calculée | `sequences.hierarchical_sequence_value` | ADR-005 |
| `NAMED_PATTERNS` | fonctions de règles sur `skill_a`/`skill_b`/`pos_a`/`band_b` (ex. `serve+1` = service → coup de fond/approche) | catalogue de patterns tennistiques reconnaissables : serve+1, approche→volée, amortie→lob, retour agressif→filet, passing | `sequences.py` (`_is_serve_plus_one` etc.) | ADR-004 §6 ; O'Shannessy (serve+1), cf. `docs/COACHING_VOCABULARY.md` §5 |
| `DEFAULT_FLOOR = 30` | seuil minimal d'effectif pour qu'une séquence soit reportée | garde-fou de fiabilité | `sequences.py`, `engine.py` | ADR-005 §2 ; à compléter par un IC, cf. J29 |

---

## 6. Moteur de matchup (J12/J23) — confrontation X vs Y

| Variable | Formule | Sens | Code | Base scientifique |
|---|---|---|---|---|
| `freq` | fréquence d'une direction/action dans un contexte donné | à quel point l'attaquant est prévisible sur cette action | `_confront_axis` | — |
| `value_win_rate` / `D_joueur(c,dir)` | taux de victoire du défenseur dans (contexte, direction) | force défensive spécifique du retourneur/défenseur | `_confront_axis` | — |
| `value_baseline` / `D̄_joueur(c)` | taux de victoire moyen du défenseur dans le contexte `c` (toutes directions confondues) | référence pour juger si une direction est un point fort ou faible | `_baseline_by_context` | — |
| `pop_edge` | `D_pop(c,dir) − D̄_pop(c)` | sur-rendement de LA POPULATION sur cette direction dans ce contexte (biais structurel, ex. le corps est plus facile pour tout le monde) | `_confront_axis` | — |
| `edge` (différence-de-différences) | `(D_joueur(c,dir) − D̄_joueur(c)) − pop_edge` | avantage PROPRE au matchup, débiaisé du biais de direction structurel | `_confront_axis` | ADR (fix J16) |
| `impact` | `freq × edge` | tri des situations : prévisibilité × avantage | `_confront_axis` | — |
| `below_floor` | `n_value < floor` (floor=30 par défaut) | marque les assertions sous le seuil de fiabilité (gardées pour l'agrégat, jamais affichées) | `_confront_axis`, `displayable` | ADR-005 §2 |
| `displayable(df)` | `edge > 0 AND NOT below_floor` | sous-ensemble réellement montré dans le rapport | `engine.displayable` | ADR-005 |
| `_pressure_fragility` | `sq_drop = sq_normal − sq_pressure` ; idem pour `shot_iq_drop`, `vacc_drop` | dégradation de X sous pression, décomposée décision vs exécution | `engine._pressure_fragility` | Klaassen & Magnus (2001) : non-iid sous enjeu |

---

## 7. Notes de lecture pour un pro (rappel rapide)

- **Shot_IQ** répond à *"a-t-il fait le bon choix ?"* — indépendant du fait que
  le coup soit rentré ou non.
- **VACC** répond à *"l'a-t-il bien exécuté ?"* — mesuré par résidu, pas par
  tracking : c'est une approximation assumée (ADR-001), pas une mesure directe
  de frappe/placement.
- **edge** n'est jamais une moyenne brute : c'est toujours un écart "propre au
  matchup", déjà nettoyé du biais de population (ex. tout le monde retourne
  mieux le corps — ce biais est retiré avant de juger le matchup X vs Y).
- **`below_floor` / `context_level`** sont les deux mécanismes qui empêchent le
  rapport d'afficher un pattern basé sur trop peu de points — mais aucun des
  deux n'est aujourd'hui accompagné d'un intervalle de confiance visible (voir
  jalon J29 dans `docs/COACHING_VOCABULARY.md`).
