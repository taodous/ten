# CONTEXTE PROJET — Outil d'analyse tactique pré-match tennis

> Contexte de référence. À lire en entier avant toute tâche de code.
> Dernière mise à jour : juin 2026 — **Phase 3 en cours**.

Ce fichier reste volontairement court. Le détail vit dans `docs/` :
- **`docs/JOURNAL.md`** — historique jour par jour (J0→J15), statuts de validation.
- **`docs/MCP_NOTATION.md`** — schéma des colonnes MCP + codes de séquence `1st`/`2nd`.
- **`docs/ADR.md`** — décisions d'architecture (ADR-001 → ADR-005).
- **`docs/SCIENCE.md`** — fondations scientifiques et références.
- **`TODO.md`** — suivi opérationnel des jalons (source de vérité du jour).
- **`report.txt`** — état réel généré du pipeline (source de vérité d'exécution).

---

## 1. VISION

Le tennis est un sport de décision. La préparation pré-match repose aujourd'hui sur
l'intuition et des stats descriptives qui disent *ce qui s'est passé*, pas *pourquoi*
ni *dans quelle situation*. Ce projet modélise les **patterns de décision
situationnels** de chaque joueur (ce qu'il fait dans telle zone, à tel score, sous
telle pression) et les confronte au profil de l'adversaire pour produire un rapport
tactique actionnable.

**Cible** : joueurs et coachs du top 50 ATP.
**Différenciation** : on ne mesure pas la qualité physique du coup (vitesse, spin)
mais la **qualité de la décision** — sélection (Shot_IQ) vs exécution (VACC). Voir
`docs/SCIENCE.md` §Chan-Fearing.

---

## 2. STRUCTURE DU RAPPORT PRÉ-MATCH (livrable)

Pour chaque matchup X vs Y :
- **Bloc 1 — Profil décisionnel de Y** : tendances directionnelles de service (côté ×
  balle), **patterns d'échange par zone/phase**, évolution sous pression. Heatmaps +
  patterns textuels (+ clips vidéo en phase ultérieure).
- **Bloc 2 — Zones d'exploitation** : situations où les tendances de Y rencontrent les
  forces de X, chiffrées + taille d'échantillon.
- **Bloc 3 — Risques à gérer** : faiblesses décisionnelles/d'exécution de X exposées
  par le style de Y.

---

## 3. ÉTAT ET ROADMAP

```
Phase 0 — POC validation métrique      ✅ COMPLÈTE (J0→J5)
Phase 1 — Extraction et encodage       ✅ COMPLÈTE (J6→J10)
Phase 2 — MVP matchup                   ✅ COMPLÈTE (J11→J15)
Phase 3 — Enrichissement tactique      ✅ COMPLÈTE (J16→J24)
```

**Acquis (résumé ; détail dans `docs/JOURNAL.md`)** : pipeline bout-en-bout MCP →
parsing/encodage → V(s)/I(s) Markov → SQ_t / Shot_IQ / VACC → `PlayerModel` →
moteur matchup → rapport 3 blocs + visuels. **141 tests verts**, AUC OOS 0.635 vs
baseline 0.534. Le moteur matchup croise désormais le couple service/retour ET
l'axe d'échange (tendance × défense par bande off/déf), avec seuil plancher.

### Phase 3 — Enrichissement tactique (COMPLÈTE)

Objectif atteint : passage d'un scouting centré service à une **analyse tactique
globale**, fondée sur les **séquences d'échange** conditionnées au contexte et
évaluées par leur valeur (ADR-003/004/005, `docs/ADR.md`).

| Jour | Tâche | Fichier principal | Statut |
|------|-------|-------------------|--------|
| J16 | **Fix** cellules dupliquées : clé de retour = contexte de service complet | `src/matchup/engine.py` | ✅ |
| J17 | Axe offensif/défensif : bande ordinale de position de contact (proxy MCP) | `src/data/encoder.py`, `src/models/player_policy.py` | ✅ |
| J18 | Taxonomie de palette tennistique (catégories de coups/phases) + extraction | `src/models/player_policy.py` | ✅ |
| J19 | Contexte d'échange enrichi pour `V(a\|s)` (origine, phase, bande off/déf, importance) | `src/models/action_value.py` | ✅ |
| J20 | Séquences tactiques (paires de coups) : extraction + valeur + Shot_IQ/VACC | `src/models/sequences.py` | ✅ |
| J21 | Conditionnement à repli hiérarchique (contexte complet → grossier → global) | `src/models/sequences.py` | ✅ |
| J22 | Détection hybride de patterns (catalogue nommé + n-grammes émergents) | `src/models/sequences.py` | ✅ |
| J23 | Moteur matchup généralisé (échange, symétrique X/Y) + seuil plancher | `src/matchup/engine.py` | ✅ |
| J24 | Rapport + visualisations enrichis (patterns d'échange, off/déf, palette) | `src/matchup/report.py`, `src/viz/` | ✅ |

Acceptation Phase 3 ✅ : le rapport produit, pour un matchup réel (Federer vs Nadal),
des assertions tactiques d'échange (au-delà du service) chiffrées, sourcées en n,
avec repli de contexte propre et zéro cellule dupliquée. Détail dans `docs/ADR.md`.

---

## 4. SOURCE DE DONNÉES

**Match Charting Project** (`JeffSackmann/tennis_MatchChartingProject`) — ~17 800
matchs, coup par coup. **Licence CC-BY-NC-SA (non-commercial — POC uniquement)**.
Volume hommes : 1 284 276 points. Schéma brut = **14 colonnes** ; les champs dérivés
(`isAce`, `rallyCount`, `isUnforced`…) sont extraits en parsant `1st`/`2nd`.
Schéma complet et codes de séquence : **`docs/MCP_NOTATION.md`**.

Accès fichiers repo (pattern fiable) :
`curl -s "https://api.github.com/repos/taodous/ten/contents/<path>"` + décodage base64.
Données MCP : `curl -sL` depuis les URLs raw GitHub. `pip install --break-system-packages`
en sandbox. ⚠️ rate-limit API GitHub : privilégier la lecture des fichiers source.

---

## 5. GRILLE TACTIQUE DU COURT

Zones de jeu : 17 par demi-court — profondeur D+/D1/D2/D3/D0 × largeur Z1–Z5
(CD large → revers large). Zones de service : T/B/W × côté Déuce/Avantage.
Table complète : `docs/MCP_NOTATION.md` §Grille.

**Axe offensif/défensif (Phase 3, ADR-004)** : score ordinal de la position de
contact, concept = 0 à la baseline, plus offensif vers le filet, plus défensif
derrière. Implémenté en **bandes ordinales** (repoussé / neutre / dans le court /
filet) reconstruites depuis les indices MCP — **pas** une valeur métrique continue
(réservée au futur tracking, ADR-002).

---

## 6. CONVENTIONS DE CODE

- **Commentaires en français**, **noms de variables/fonctions en anglais**.
- Notation métriques du projet : `V`, `SQ`, `PQ`, `Shot_IQ`, `VACC`, `pi_p`.
- Noms explicites : `win_probability = compute_V(state)`, pas `wp = calc(s)`.
- État relatif au serveur (imposé par AD_IN/AD_OUT et le Markov). Structures `state`
  / `action` détaillées : voir `docs/MCP_NOTATION.md` §Structures.

---

## 7. POINTS D'ATTENTION CRITIQUES

- **Licence CC-BY-NC-SA** : jamais d'usage commercial des données MCP.
- **Player1 = premier serveur** (pas forcément le gagnant).
- **Codes `1st`/`2nd` complexes** : lire `data/raw/mcp/data_dictionary.txt` et
  `docs/MCP_NOTATION.md` avant tout parsing.
- **Fragmentation des contextes** : chaque axe ajouté (importance × phase × côté ×
  zone) multiplie les cellules rares → c'est la cause du bug de cellules dupliquées
  (J16) et la raison du repli hiérarchique (J21) et du seuil plancher (J23).
- **Anti-fuite (ADR-001)** : l'issue d'un coup ne doit jamais entrer dans sa propre
  valeur d'action → CV par match. **Sélection** : le max de Shot_IQ ne porte que sur
  le support de `pi_p`, jamais l'espace théorique.
- **Point de vue d'une séquence à deux frappeurs** : valeur exprimée du point de vue
  du joueur de référence (celui dont on lit le pattern) — ADR-005.
- Toujours vérifier `pd.isnull()` avant agrégation.

---

## 8. RÉFÉRENCES

Newton & Aslam (2006), Klaassen & Magnus (2001), Chan/Fearing/Fernandes/Kovalchik
(2021, arXiv:2110.01527), Kovalchik et al. (2020), Sackmann (MCP). Détail et usage
de chaque référence : **`docs/SCIENCE.md`**.