# CONTEXTE PROJET — Outil d'analyse tactique pré-match tennis

> **Ce fichier est le contexte de référence du projet. Il doit être lu en intégralité avant toute tâche de code.**
> Dernière mise à jour : juin 2026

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

### Phase 1
- Encoder les données d'un joueur sur sa dernière saison
- Produire un profil de tendances situationnelles lisible
- Validation par un expert tennis

### Phase 2
- Rapport pré-match pour un vrai matchup à venir
- Validation par un coach professionnel

### Phase 3
- Automatisation du pipeline, interface utilisateur, premiers clients
- Licence de données obligatoire avant toute vente

---

## 4. SOURCE DE DONNÉES — PHASE 0

### Match Charting Project (Jeff Sackmann)
- **GitHub** : `JeffSackmann/tennis_MatchChartingProject`
- **Volume** : 17 000+ matchs annotés coup par coup
- **Licence** : CC-BY-NC-SA (non-commercial — POC uniquement, ne pas utiliser pour vente)
- **Fichiers principaux** :
  - `charting-m-points.csv` — données point par point, hommes
  - `charting-w-points.csv` — données point par point, femmes
  - `charting-m-matches.csv` — métadonnées des matchs, hommes
  - `charting-w-matches.csv` — métadonnées des matchs, femmes
  - `charting-m-stats-*.csv` — agrégats match-level
  - `data_dictionary.txt` — dictionnaire des colonnes

### Colonnes clés du fichier `-points-`

| Colonne | Description |
|---------|-------------|
| `match_id` | Identifiant unique du match |
| `Pt` | Numéro du point dans le match (commence à 1) |
| `Set1 / Set2` | Sets gagnés par Player1 / Player2 jusqu'ici |
| `Gm1 / Gm2` | Jeux gagnés dans le set actuel |
| `Pts` | Score du jeu en cours (ex: "30-15") |
| `Svr` | `1` si Player1 sert, `2` sinon |
| `Ret` | `1` si Player1 retourne, `2` sinon |
| `1st` | Séquence de codes décrivant le premier service + échange |
| `2nd` | Séquence de codes pour le deuxième service si applicable |
| `1stIn` | `1` si le 1er service est entré |
| `isAce` | `TRUE` si ace |
| `isDouble` | `TRUE` si double faute |
| `isUnret` | `TRUE` si service non retourné |
| `isRallyWinner` | `TRUE` si winner en échange |
| `isForced` | `TRUE` si faute forcée |
| `isUnforced` | `TRUE` si faute non-forcée |
| `PtWinner` | `1` si Player1 gagne le point, `2` sinon |
| `isSvrWinner` | `1` si le serveur gagne le point |
| `rallyCount` | Nombre de coups dans l'échange (service inclus, erreur exclue) |
| `TB?` | `1` si le point est dans un tie-break |
| `TbSet` | `1` si le set se décide au tie-break |

### Format des codes de séquence (colonne `1st` et `2nd`)
Les colonnes `1st` et `2nd` contiennent des séquences brutes de codes. Exemples :
- `4` = ace côté T
- `6` = double faute
- `f28@f35n` = service entré + coup droit croisé + revers croisé + filet
- La notation complète est dans l'onglet "Instructions" du fichier Excel MCP

**Codes de direction** (après le type de coup) :
- `1` = côté coup droit du frappeur (DTL ou croisé selon situation)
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

La win probability à chaque niveau est calculable analytiquement depuis la probabilité de gagner un point sur service `p_A` et `p_B` :

```
P(gagner un jeu | p) → P(gagner un set | p) → P(gagner le match | p)
```

**Référence** : Newton, P.K. & Aslam, K. (2006). *Monte Carlo Tennis*. SIAM Review, 48(4), 722–742.

**Usage dans le projet** : calcul de l'état de score `s` et de son importance `I(s)`.

### 5.2 Non-iid et effets de pression — Klaassen & Magnus (2001)

Les points en tennis ne sont **ni indépendants ni identiquement distribués** (non-iid) :
- Gagner le point précédent a un effet positif sur le suivant (momentum)
- Aux points *importants*, le serveur a plus de difficultés
- Ces effets sont mesurables et quantifiés

**Formulation** : `P(gagner le point t) = f(Q_A, Q_B, D_t, I_t)`
où `Q` = qualité du joueur, `D_t` = variable de dynamique (dépendance), `I_t` = importance du point.

**L'importance d'un point** `I(s)` est définie comme :
```
I(s) = P(gagner le match | gagner le point t) - P(gagner le match | perdre le point t)
```

**Référence** : Klaassen, F.J.G.M. & Magnus, J.R. (2001). *Are Points in Tennis Independent and Identically Distributed?* Journal of the American Statistical Association, 96(454).

**Usage dans le projet** : pondération des points par leur importance dans les analyses de pression ; correction des biais dans les modèles de tendance.

### 5.3 Distinction Sélection vs Exécution — Chan & Fearing et al. (2021)

**C'est la valeur ajoutée différenciante du projet.**

La qualité d'un coup se décompose en deux composantes indépendantes :

```
SQ_t = Shot_IQ_t + VACC_t
```

- **Shot_IQ_t (Sélection)** : La décision tactique était-elle bonne ? Mesure le coût de ne pas avoir joué l'action optimale dans cette situation.
  ```
  Shot_IQ_t = V(s | a_optimal) - V(s | a_chosen)
  ```

- **VACC_t (Exécution / Value Added by Correct Contact)** : L'action choisie a-t-elle été bien exécutée ? Mesure la qualité du placement réel vs l'intention.

**Référence** : Chan, T.C.Y., Fearing, D., Fernandes, C. & Kovalchik, S. (2021). *A Markov process approach to untangling intention versus execution in tennis.* arXiv:2110.01527.

**Modèle sous-jacent** : MDP (Markov Decision Process) sur espace d'états (positions des deux joueurs + type de coup) et espace d'actions (zones cibles du court). Les distributions d'exécution sont des gaussiennes bivariées sur les zones d'atterrissage (framework VON CRAMM, Kovalchik et al. 2020).

### 5.4 Métriques dérivées — Formules de référence

#### Win Probability V(s)
```
V(s) = P(gagner le point | état courant s)
état s = (score, phase du point, positions, type de coup)
```

#### Shot Quality SQ
```
SQ_t = V(s_{t+1}) - V(s_t)
```
Positif = coup favorable au frappeur. Négatif = coup défavorable.

#### Point Quality PQ
```
PQ = max_t V(s_t) - V(s_0)          # pic de domination atteint
     OU
PQ = Σ_t γ^(T-t) × SQ_t             # somme pondérée (coups récents > importants)
```

#### Profil décisionnel du joueur π_p
```
π_p(a_t | s_t) = P(joueur p choisit action a dans situation s)
```
Estimé par **behavioral cloning** (imitation learning) sur l'historique du joueur.

---

## 6. ARCHITECTURE DU SYSTÈME

```
┌─────────────────────────────────────────────────────────────┐
│                     PIPELINE DE DONNÉES                       │
│  Données brutes MCP → Standardisation → Encodage situationnel│
│  (score, zone, type, direction, importance du point)          │
└─────────────────────────────┬───────────────────────────────┘
                              │
             ┌────────────────▼────────────────┐
             │         MODÈLE DE VALEUR         │
             │  V(s) = P(gagner le point | s)   │
             │  Chaîne de Markov hiérarchique   │
             │  Entraîné sur données historiques│
             └────────────────┬────────────────┘
                              │
        ┌─────────────────────┴──────────────────────┐
        │                                              │
        ▼                                              ▼
┌───────────────────┐                    ┌────────────────────┐
│  MODÈLE JOUEUR X  │                    │  MODÈLE JOUEUR Y   │
│  π_X(a_t | s_t)   │                    │  π_Y(a_t | s_t)    │
│  Behavioral clone │                    │  Behavioral clone  │
└────────┬──────────┘                    └─────────┬──────────┘
         │                                          │
         └──────────────┬───────────────────────────┘
                        │
                        ▼
              ┌──────────────────┐
              │  MOTEUR MATCHUP  │
              │  Confrontation   │
              │  X vs Y          │
              └────────┬─────────┘
                       │
                       ▼
         ┌─────────────────────────┐
         │   GÉNÉRATEUR RAPPORT    │
         │  Blocs 1, 2, 3          │
         │  Heatmaps + texte       │
         └─────────────────────────┘
```

---

## 7. GRILLE TACTIQUE DU COURT

Référentiel standard utilisé dans tout le projet :

```
Origine : Centre géométrique du court
Axe x   : Largeur (positif = côté déuce pour droitier)
Axe y   : Longueur (positif = fond de court du joueur frappeur)
```

### Zones de jeu (17 zones par demi-court)

| Profondeur | Z1 (CD large) | Z2 (CD mil.) | Z3 (Centre) | Z4 (Rv mil.) | Z5 (Rv large) |
|-----------|--------------|-------------|------------|-------------|--------------|
| **D+** (montée) | 1+ | 2+ | 3+ | 4+ | 5+ |
| **D1** (court, < 6.4m filet) | 11 | 12 | 13 | 14 | 15 |
| **D2** (milieu) | 21 | 22 | 23 | 24 | 25 |
| **D3** (profond, < 1m fond) | 31 | 32 | 33 | 34 | 35 |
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
⏳ Vitesse de balle (service + échanges)
⏳ Dégagement au-dessus du filet

### Non faisable actuellement
❌ Spin (rpm + axe) — non extractible depuis broadcast standard
❌ Vitesse 3D précise à 200+ km/h depuis caméra 25-30fps
❌ Données biomécaniques

---

## 9. CONVENTIONS DE CODE

### Langue
- **Commentaires de code** : français (langue du projet)
- **Noms de variables / fonctions** : anglais (convention data science)
- **Noms des métriques** : notation du projet (V, SQ, PQ, Shot_IQ, VACC, pi_p)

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
Un état `s` est un dictionnaire (ou dataclass) contenant au minimum :
```python
state = {
    "set1": int,          # sets gagnés par Player1
    "set2": int,          # sets gagnés par Player2
    "gm1": int,           # jeux gagnés dans le set actuel
    "gm2": int,
    "pts": str,           # score du jeu (ex: "30-15", "Deuce", "Ad-40")
    "server": int,        # 1 ou 2
    "is_tiebreak": bool,
    "rally_index": int,   # numéro du coup dans l'échange (0 = service)
    "phase": str,         # "serve", "return", "rally"
    # Optionnel si disponible :
    "zone_striker": str,  # zone du joueur frappeur (D0, D1, D2, D3, D+) × (Z1-Z5)
    "zone_opponent": str, # zone de l'adversaire
    "shot_type": str,     # f, b, r, s, v, o, u, z
}
```

### Structure d'une action
```python
action = {
    "shot_type": str,     # f, b, r, s, v, o, u, z
    "direction": int,     # 1 (CD), 2 (centre), 3 (revers)
    "depth": str,         # D1, D2, D3
    "target_zone": str,   # zone cible dans la grille
}
```

---

## 10. FICHIERS ET STRUCTURE DU PROJET

```
project/
├── CONTEXT.md              ← ce fichier
├── data/
│   ├── raw/                ← données MCP brutes (ne pas modifier)
│   │   ├── charting-m-points.csv
│   │   ├── charting-m-matches.csv
│   │   └── ...
│   ├── processed/          ← données nettoyées et encodées
│   └── features/           ← features pour modélisation
├── src/
│   ├── data/
│   │   ├── loader.py       ← chargement et parsing des données MCP
│   │   ├── encoder.py      ← encodage situationnel des coups
│   │   └── score_parser.py ← parsing du score en état structuré
│   ├── models/
│   │   ├── markov.py       ← chaîne de Markov hiérarchique + V(s)
│   │   ├── importance.py   ← calcul I(s) = importance du point
│   │   ├── shot_quality.py ← SQ_t, Point Quality, Shot IQ
│   │   └── player_policy.py ← π_p = profil décisionnel du joueur
│   ├── matchup/
│   │   ├── engine.py       ← confrontation des profils X vs Y
│   │   └── report.py       ← génération du rapport pré-match
│   └── viz/
│       ├── heatmaps.py     ← visualisations heatmap du court
│       └── charts.py       ← graphiques de tendances
├── notebooks/
│   ├── 00_data_exploration.ipynb
│   ├── 01_markov_model.ipynb
│   ├── 02_shot_quality.ipynb
│   └── 03_player_profiles.ipynb
└── tests/
    └── ...
```

---

## 11. JALONS TECHNIQUES PHASE 0

Les tâches à accomplir en Phase 0, dans l'ordre :

1. **Parsing MCP** : charger `charting-m-points.csv`, parser les codes `1st`/`2nd`, extraire type/direction/issue de chaque coup
2. **Encodage du score** : transformer `Set1/Set2`, `Gm1/Gm2`, `Pts`, `TB?` en état de Markov structuré
3. **Calcul V(s)** : implémenter la chaîne de Markov hiérarchique (Newton & Aslam 2006) — P(point) → P(jeu) → P(set) → P(match)
4. **Calcul I(s)** : importance de chaque point (Klaassen & Magnus 2001)
5. **Calcul SQ_t** : delta V entre états consécutifs pour chaque coup
6. **Validation** : entraîner un modèle de prédiction d'issue de point sur train, évaluer AUC/log-loss sur test vs baseline score-only
7. **Profil joueur** : calculer π_p pour un joueur donné sur ses derniers matchs

---

## 12. POINTS D'ATTENTION CRITIQUES

- **Licence CC-BY-NC-SA** : toutes les données MCP sont non-commerciales. Ne jamais utiliser dans un contexte commercial sans accord.
- **Player1 = premier serveur** : dans les fichiers MCP, Player1 est *toujours* celui qui a servi en premier, pas forcément le gagnant.
- **Codes de séquence** : les colonnes `1st` et `2nd` contiennent des séquences brutes complexes. Se référer au data_dictionary.txt et aux instructions MCP avant parsing.
- **Données manquantes** : certains matchs ont des données incomplètes (direction non annotée, etc.). Toujours vérifier `pd.isnull()` avant agrégation.
- **Biais de sélection MCP** : les matchs sont annotés par des volontaires — il y a un biais vers les grands tournois et les joueurs populaires. En tenir compte dans les analyses de représentativité.
- **Score "Deuce"** : le score "Deuce" peut être suivi de multiples échanges. Le modèle de Markov doit gérer correctement les états Deuce / Ad-In / Ad-Out.

---

## 13. RÉFÉRENCES SCIENTIFIQUES

| Référence | Usage dans le projet |
|-----------|---------------------|
| Newton & Aslam (2006). *Monte Carlo Tennis.* SIAM Review 48(4). | Modèle V(s), chaîne de Markov hiérarchique |
| Klaassen & Magnus (2001). *Are Points in Tennis iid?* JASA 96(454). | Non-iid, importance I(s), effets de pression |
| Chan, Fearing, Fernandes & Kovalchik (2021). *Markov process approach to untangling intention versus execution in tennis.* arXiv:2110.01527. | Shot IQ vs VACC, décomposition sélection/exécution |
| Kovalchik et al. (2020). *Space-Time VON CRAMM.* Zelus Analytics. | Framework de génération de trajectoires, SQ_t |
| Sackmann, J. *Match Charting Project.* github.com/JeffSackmann | Source de données Phase 0 |
