# FONDATIONS SCIENTIFIQUES

> Cadres théoriques et formules de référence. Voir `docs/ADR.md` pour les choix
> d'implémentation qui en découlent, et `docs/COACHING_VOCABULARY.md` pour le
> mapping détaillé entre ce vocabulaire scientifique/technique et le
> vocabulaire employé par les coachs.

## Markov hiérarchique — Newton & Aslam (2006)

Le score du match est une chaîne de Markov à 4 niveaux : Point → Jeu → Set → Match.
La win probability à chaque niveau se calcule analytiquement depuis `p_A`/`p_B`
(probabilité de gagner un point sur son service) :
`P(jeu | p) → P(set | p) → P(match | p)`.

Réf. : Newton, P.K. & Aslam, K. (2006). *Monte Carlo Tennis*. SIAM Review 48(4),
722–742. → usage : `V(s)`, solveur `markov.py`.

## Non-iid et pression — Klaassen & Magnus (2001)

Les points ne sont ni indépendants ni identiquement distribués : momentum (gagner le
point précédent aide le suivant) et difficulté accrue du serveur aux points importants.

Importance d'un point :
```
I(s) = P(gagner le match | gagner le point t) − P(gagner le match | perdre le point t)
```

Réf. : Klaassen, F.J.G.M. & Magnus, J.R. (2001). *Are Points in Tennis iid?*
JASA 96(454). → usage : `I(s)`, conditionnement par pression.

## Sélection vs exécution — Chan, Fearing, Fernandes & Kovalchik (2021)

**Valeur ajoutée différenciante du projet.**
```
SQ_t = Shot_IQ_t + VACC_t
Shot_IQ_t = V(s | a_optimal) − V(s | a_chosen)   # qualité de la DÉCISION
VACC_t    = qualité de l'EXÉCUTION (placement réel vs intention)
```
Réf. : arXiv:2110.01527. → usage : `shot_quality.py`, décomposition (ADR-001).

## Qualité de coup / trajectoires — Kovalchik et al. (2020)

*Space-Time VON CRAMM* (Zelus Analytics). La qualité d'un coup = variation de win
probability qu'il produit. → usage : `SQ_t`, `point_value_trajectory`.

## Taxonomie de coups par tracking — Kovalchik & Reid (2018)

Construction empirique (clustering fonctionnel multi-étapes non supervisé) d'une
taxonomie de coups à partir de données Hawk-Eye de l'Open d'Australie (Game
Insight Group, Tennis Australia) : 13 à 17 types de coups identifiés selon le
sexe et le côté, plus de variété en coup droit/retour qu'en revers. C'est la
référence "gold standard" pour la position de contact / le type de coup, mais
elle nécessite du tracking. → usage : **validation conceptuelle** de
`off_def_band` et `skill_type` (proxys MCP-only, cf. ADR-002 et
`docs/COACHING_VOCABULARY.md` §2/§4) — pas une source d'implémentation directe
tant que le tracking (backlog) n'est pas activé.

Réf. : Kovalchik, S. & Reid, M. (2018). *A shot taxonomy in the era of tracking
data in professional tennis*. Journal of Sports Sciences, 36(18), 2096–2104.
https://doi.org/10.1080/02640414.2018.1438094

## Patterns de jeu et longueur d'échange — O'Shannessy (Brain Game Tennis)

Craig O'Shannessy (analyste stratégie ATP/Wimbledon, ex-Team Djokovic
2017-2019) documente empiriquement, sur de larges échantillons de matchs
professionnels, que la majorité des points au tennis pro se terminent dans les
**4 premiers coups** (service, retour, serve+1, return+1 — le concept des
« First 4 Shots »), avec des proportions typiquement de l'ordre de 59 à 67%
des points selon les tournois. Trois tranches de longueur d'échange sont
généralement distinguées : 0-4, 5-8, 9+ coups.

→ usage : justifie l'introduction d'un axe `rally_length_bucket` (backlog,
`docs/COACHING_VOCABULARY.md` §5, jalon proposé J26) et la lecture du catalogue
`NAMED_PATTERNS["serve+1"]` (`sequences.py`, J22) comme un pattern de premier
plan plutôt qu'un pattern parmi d'autres.

Réf. : O'Shannessy, C. — Brain Game Tennis, *The First 4 Shots*.
https://braingametennis.com/the-first-4-shots/ ;
TargetBound, *The Serve Plus One in Tennis* (synthèse citant USTA 2021).
https://targetboundsports.com/en/serve-plus-one

## Directions de coup — Wardlaw Directionals

Système de référence enseigné en formation de coachs (Paul Wardlaw) : la
décision croisé vs long de ligne dépend de la géométrie balle-entrante/
balle-sortante par rapport au corps du frappeur (coup "extérieur" → croisé à
haute marge d'erreur ; coup "intérieur" → opportunité de changement de
direction, plus risqué). → usage : reclassement prévu de la direction
d'échange du code (`fh_side`/`middle`/`bh_side` → croisé/ligne/décroisé),
cf. `docs/COACHING_VOCABULARY.md` §1, jalon proposé J25.

Réf. : Wardlaw, P. — *Wardlaw Directionals*.
https://mytennistools.com/wardlaw-directionals-paul-wardlaw/

## Situations de jeu — cadre ITF/PTR

Cadre de coaching standard découpant le jeu en situations : service, retour,
échange de fond de court, montée au filet/volée, passing-shots et lobs,
défense sur lob. → usage : validation du mapping `game_phase` du code
(`docs/COACHING_VOCABULARY.md` §3) ; a motivé le jalon proposé J28 (distinguer
défense fond de court vs défense contre adversaire au filet, deux situations
que le cadre ITF sépare et que le code actuel fusionne).

Réf. : présentation standard des « 6 game situations », reprise dans la
plupart des manuels de formation ITF/PTR/USPTA.

## Fiabilité et seuils d'échantillon — analyse notationnelle du sport

La littérature d'analyse de performance sportive traite explicitement la
question de la fiabilité d'un "profil" construit sur un échantillon
d'observations : il n'existe pas de seuil universel validé, la pratique
recommandée étant un contrôle explicite de stabilité (test-retest, intervalle
de confiance) plutôt qu'un seuil fixe choisi a priori. → usage : a motivé le
jalon proposé J29 (intervalle de confiance de Wilson en complément du plancher
fixe `n≥30` d'ADR-005).

Réf. : O'Donoghue, P. (2007). *Reliability issues in performance analysis*.
International Journal of Performance Analysis in Sport, 7(1), 35-48. ;
Cooper, S.-M., Hughes, M., O'Donoghue, P. & Nevill, A. (2007). *A simple
statistical method for assessing the reliability of data entered into sport
performance analysis systems*. Int. J. Perform. Anal. Sport, 7, 87–109.

## Métriques de référence

```python
V(s)      = P(gagner | état courant s)
SQ_t      = V(s_{t+1}) − V(s_t)
PQ        = max_t V(s_t) − V(s_0)          # pic de domination
          OU Σ_t γ^(T−t) · SQ_t            # somme pondérée
pi_p(a|s) = P(joueur p choisit a dans s)   # behavioral cloning
```

## Table des références

| Référence | Usage |
|-----------|-------|
| Newton & Aslam (2006), SIAM Review 48(4) | V(s), chaîne de Markov |
| Klaassen & Magnus (2001), JASA 96(454) | I(s), effets de pression |
| Chan, Fearing, Fernandes & Kovalchik (2021), arXiv:2110.01527 | Shot_IQ vs VACC |
| Kovalchik et al. (2020), Space-Time VON CRAMM, Zelus | SQ_t, trajectoires |
| Kovalchik & Reid (2018), J. Sports Sciences 36(18) | Taxonomie de coups, validation off_def/palette |
| O'Shannessy, Brain Game Tennis | First 4 Shots, serve+1, longueur d'échange |
| Wardlaw Directionals | Croisé vs long de ligne (vocabulaire coach) |
| 6 game situations (ITF/PTR) | Mapping des phases de jeu |
| O'Donoghue (2007), IJPAS 7(1) | Fiabilité et seuils d'échantillon |
| Sackmann, J., Match Charting Project | Source de données |