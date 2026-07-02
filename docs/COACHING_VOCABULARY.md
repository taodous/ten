# VOCABULAIRE COACH — mapping et validation scientifique

> Objectif de ce document : faire correspondre chaque taxonomie interne du code
> (`off_def_band`, `game_phase`, `skill_type`, directions d'échange, catalogue
> de patterns, seuils d'échantillon) au vocabulaire que connaît un coach ATP,
> et sourcer chaque choix par la littérature de coaching ou la recherche en
> analyse de performance. Objectif final : qu'un pro puisse lire le rapport
> `ten` sans avoir à apprendre le jargon du code.
>
> Convention : chaque ligne donne (1) le terme actuel du code, (2) le terme
> coach recommandé en français, (3) l'équivalent anglais standard, (4) la
> source qui le valide, (5) une note d'écart si le mapping n'est pas parfait.

---

## 1. Directions d'échange (`fh_side` / `middle` / `bh_side`)

**Constat.** Le code actuel (`rally_direction_profile`, `RALLY_DIR_FR`) code la
direction d'un coup d'échange comme "côté coup droit" / "au centre" / "côté
revers" — une référence au **côté du frappeur qui reçoit**, pas à la géométrie
du coup joué. C'est un jargon d'ingénieur de données, pas un jargon de coach.

**Vocabulaire de référence.** Le tennis de haut niveau décrit une direction de
coup selon la géométrie **balle ↔ joueur** (les « Wardlaw Directionals »,
système développé par le coach universitaire Paul Wardlaw et largement enseigné
en formation de coachs US) :

- **Coup extérieur (outside groundstroke)** : la balle croise devant le corps du
  frappeur → la réponse naturelle et la plus fiable est le **croisé**
  (*cross-court*), sans changement de direction, angle de sortie de raquette
  proche de 90°, marge d'erreur nettement supérieure (jusqu'à ~1,5 m de plus
  qu'en ligne selon les mesures de terrain citées par Wardlaw et la littérature
  de "rally tolerance").
- **Coup intérieur (inside groundstroke)** : la balle ne croise pas le corps →
  c'est l'opportunité de **changer de direction**, en **long de ligne**
  (*down-the-line*) ou en **décroisé/inside-out** — un coup plus risqué
  (angle de déflexion) mais qui ouvre le court.

Sources :
- Wardlaw, P. — *Wardlaw Directionals* (système de référence enseigné en
  formation de coachs, repris par de nombreux clubs et fédérations universitaires
  US) : https://mytennistools.com/wardlaw-directionals-paul-wardlaw/
- Feel Tennis, *How To Hit Accurately Cross Court And Down The Line* (explication
  technique de l'angle de déflexion croisé/ligne) :
  https://www.feeltennis.net/cross-court-down-the-line/
- Fault Tolerant Tennis, *The Power of Patience* (marge d'erreur croisé vs ligne,
  citant les Wardlaw Directionals) : https://faulttoleranttennis.com/the-power-of-patience/

**Mapping recommandé.**

| Code actuel | Terme coach FR recommandé | EN standard | Source |
|---|---|---|---|
| `fh_side` (direction visée côté CD du frappeur) | à préciser selon géométrie réelle : **croisé** si la balle continue vers le même côté qu'elle est arrivée, **décroisé / inside-out** si le coup change de direction depuis une balle intérieure | cross-court / inside-out | Wardlaw Directionals |
| `middle` | **au centre / à travers le milieu** | down the middle | vocabulaire standard, cf. tableau §3 |
| `bh_side` | **long de ligne** si changement de direction vers le revers, **croisé revers** sinon | down-the-line / cross-court (backhand side) | Wardlaw Directionals |

**Écart identifié.** Le MCP encode `direction` du point de vue du **court**
(côté visé : 1/2/3 ou fh/bh/middle selon le contexte), pas du point de vue
**balle-entrante vs balle-sortante** du frappeur (ce qui définit croisé/ligne
au sens Wardlaw). Pour vraiment parler "croisé/ligne", il faut croiser la
direction du coup *reçu* (`prev_event.direction`) avec la direction du coup
*joué* — l'info est présente dans les données déjà extraites (`shot_type`,
`direction`), ce n'est **pas** une nouvelle fonctionnalité, juste un
recalcul/relabeling. C'est le premier jalon proposé en §7 (J25).

---

## 2. Bande offensive/défensive (`off_def_band`)

**Constat.** Le code utilise 4 bandes ordinales : `repousse` / `neutre` /
`dans_le_court` / `filet`.

**Validation scientifique.** L'idée qu'une position de frappe plus avancée
(intérieure au court) augmente la probabilité de gagner le point est bien
établie empiriquement dans la recherche utilisant des données de tracking
(Hawk-Eye) : le Game Insight Group de Tennis Australia (Kovalchik & Reid) a
construit une taxonomie de coups par clustering fonctionnel sur des données
de tracking, confirmant que le type/position de frappe est un facteur
structurant du jeu à haut niveau, avec davantage de variété en coup droit et
en retour qu'au service. Cette approche, plus fine (13 à 17 clusters selon le
sexe/le côté), est la référence "gold standard", mais elle nécessite du
tracking — donc hors de portée du POC MCP-only (ADR-002).

Source :
- Kovalchik, S. & Reid, M. (2018). *A shot taxonomy in the era of tracking
  data in professional tennis*. Journal of Sports Sciences, 36(18), 2096–2104.
  https://doi.org/10.1080/02640414.2018.1438094

**Conclusion pour `ten`.** La bande ordinale à 4 niveaux reste un choix
raisonnable et défendable en absence de tracking (c'est un proxy grossier mais
dans la bonne direction causale), **à condition de le présenter comme tel** au
pro plutôt que de le faire passer pour une mesure continue. Le vocabulaire coach
correspondant existe et est standard :

| Code (`off_def_band`) | Terme coach FR | EN standard | Note |
|---|---|---|---|
| `repousse` | **repoussé / en défense / derrière la ligne** | pushed back / defensive | Correspond à la situation "en difficulté" décrite en formation FFT/ITF |
| `neutre` | **échange neutre / à la relance** | neutral rally | Position de fond de court standard |
| `dans_le_court` | **à l'intérieur du court / prise de balle tôt** | inside the court / taking the ball early | Terme consacré en coaching (ex. "inside-out forehand" suppose une prise de balle avancée) |
| `filet` | **au filet / à la volée** | at net | Standard |

---

## 3. Phases de jeu (`game_phase`) et les "situations de jeu" ITF/PTR

**Constat.** Le code utilise : `service`, `retour`, `construction`, `defense`,
`transition`, `filet`, `neutre`.

**Vocabulaire de référence.** Le découpage classique enseigné en formation de
coach (ITF/PTR/USPTA) distingue historiquement les **situations de jeu**
(*game situations*), qui structurent la plupart des programmes de formation :

1. **Service** (serving)
2. **Retour de service** (returning the serve)
3. **Échange de fond de court** (baseline rallying)
4. **Montée au filet et jeu de volée** (approaching and volleys)
5. **Passing-shots et lobs** (contre un adversaire monté)
6. **Défense sur lob / smash de récupération** (lob recovery)

Source : présentation standard des "6 game situations" en formation de coach,
cf. par ex. https://www.streetdirectory.com/travel_guide/205623/recreation_and_sports/the_6_game_situations_in_tennis.html
(reprend un découpage classique retrouvé dans la plupart des manuels ITF/PTR).

**Mapping recommandé.**

| Code (`game_phase`) | Situation de jeu coach FR | Situation ITF/PTR (EN) |
|---|---|---|
| `service` | Service | Serving |
| `retour` | Retour | Returning the serve |
| `construction` / `neutre` | Échange de fond de court (construction de point) | Baseline rallying |
| `transition` | Montée au filet (approche) | Approaching |
| `filet` | Jeu au filet (volée) | Volleys / at net |
| `defense` | Défense (repoussé, lob, récupération) | Passing shots and lobs / lob recovery (subi) |

**Écart identifié.** Le découpage ITF distingue **jouer un passing/lob contre
un adversaire au filet** (situation 5) de **défendre en étant soi-même repoussé
en fond de court** (situation "defense" du code, plus proche de la 3/6). Le
code actuel fusionne ces deux réalités tactiques très différentes (subir la
domination du filet adverse vs. subir un coup profond en fond de court) dans
la même bande `repousse` / phase `defense`. C'est un candidat d'affinement
(voir J27 en §7) : distinguer "défense contre adversaire au filet" (le patient
doit jouer passing/lob) de "défense en fond de court" (le patient doit
reconstruire l'échange).

---

## 4. Palette de coups (`skill_type`)

**Constat.** Taxonomie actuelle : `cd_fond`, `revers_fond`, `slice`, `volee`,
`smash`, `amorti`, `lob`, `approche`, `passing`, `service`, `retour`, `autre`.

**Validation.** Cette liste recoupe fidèlement le vocabulaire de coaching
standard (coup droit / revers de fond de court, volée, smash, amorti, lob,
approche, passing) — aucun terme exotique. C'est cohérent avec les catégories
utilisées dans la littérature d'analyse notationnelle du tennis (les coups sont
systématiquement classés par famille technique + par rôle tactique dans le
point). La seule chose à vérifier : que `amorti` (drop shot) ne soit pas confondu
avec le `slice` d'approche dans l'encodage MCP (le code MCP distingue bien `slice`
et `dropshot`, donc l'implémentation actuelle est correcte — à confirmer par un
test de contrôle qualité, cf. §7 J28).

**Aucun changement de vocabulaire nécessaire ici** — le point faible n'est pas
la liste des coups, mais l'absence de la brique "longueur d'échange" (voir §5)
qui est, elle, structurante dans le vocabulaire de coaching moderne.

---

## 5. Le chaînon manquant : longueur d'échange (« rally length buckets »)

**Constat.** Le modèle actuel n'a **aucune notion de longueur d'échange**
(nombre de coups dans le point). C'est la plus grosse lacune de vocabulaire par
rapport à l'analyse de coaching moderne au niveau ATP.

**Pourquoi c'est central.** Craig O'Shannessy (analyste stratégie ATP/Wimbledon,
ex-membre de l'équipe de Novak Djokovic 2017-2019) a popularisé le concept des
**« First 4 Shots »** : au tennis professionnel, la majorité des points se
terminent en 0 à 4 coups (service, retour, service+1, retour+1) — l'analyse
détaillée sur les points de Grand Chelem montre que sur les quatre tournois du
Grand Chelem, en moyenne ~59% des points durent 1 à 4 coups (jusqu'à 67% à
l'Open d'Australie), une proportion qui augmente encore chez les jeunes
joueurs à mesure qu'ils progressent. Les trois longueurs de rallye
habituellement distinguées dans ce cadre sont : **0-4 coups**, **5-8 coups**,
**9+ coups**.

Sources :
- O'Shannessy, C. — Brain Game Tennis, *The First 4 Shots* :
  https://braingametennis.com/the-first-4-shots/ et
  https://braingametennis.com/features/blog/
- TargetBound, *The Serve Plus One in Tennis* (synthèse académique/coaching,
  citant USTA 2021 et données par tranche d'âge) :
  https://targetboundsports.com/en/serve-plus-one
- Corroboré académiquement : Kovalchik et al. notent que "les points courts
  (0-4 coups) sont déterminants dans l'issue des matchs" en gazon élite —
  cf. réf. Journal of Sports Sciences citée en §2.

**Ce que ça implique pour `ten`.** Le vocabulaire `serve+1` / `return+1` existe
déjà dans le catalogue de patterns nommés (`NAMED_PATTERNS["serve+1"]`, J22) —
bonne nouvelle, le concept est là. Ce qui manque : (a) présenter le rapport
selon la structure standard "premiers 4 coups / échange 5-8 / échange long 9+"
que le pro reconnaîtra immédiatement, et (b) montrer où se situe chaque
matchup dans cette distribution (un joueur qui vit du serve+1 face à un
joueur qui vit du rallye long, c'est LE point de friction tactique qu'un coach
cherche en premier). C'est le jalon J26 proposé en §7.

---

## 6. Fiabilité et seuils d'échantillon (`floor`, `min_freq`, `n≥30`)

**Constat.** ADR-005 fixe un plancher `n≥30` "à calibrer empiriquement" — non
calibré à ce jour.

**Ce que dit la littérature.** L'analyse de performance sportive (notational
analysis) traite explicitement la question de la fiabilité d'un "profil de
performance" construit sur un échantillon d'observations : Peter O'Donoghue,
référence du domaine, souligne que présenter un "profil normatif" suppose
implicitement d'avoir atteint une stabilité statistique suffisante, et que la
fiabilité doit être mise en balance avec la précision recherchée (plus on
segmente finement le contexte, moins chaque cellule est fiable — exactement le
problème documenté par ADR-005 et le bug J16). Il n'existe pas de seuil
magique universel dans la littérature ; la pratique recommandée est un calcul
de stabilité empirique (par ex. test-retest sur sous-échantillons, ou
intervalle de confiance explicite autour de chaque fréquence/valeur reportée)
plutôt qu'un seuil fixe choisi a priori.

Sources :
- O'Donoghue, P. (2007). *Reliability issues in performance analysis*.
  International Journal of Performance Analysis in Sport, 7(1), 35-48.
- Cooper, S.-M., Hughes, M., O'Donoghue, P., & Nevill, A. (2007). *A simple
  statistical method for assessing the reliability of data entered into sport
  performance analysis systems*. Int. J. Perform. Anal. Sport, 7, 87–109.

**Recommandation concrète pour `ten`.** Ne pas se contenter de vérifier "le
seuil n≥30 est-il le bon nombre ?" mais **remplacer une partie du raisonnement
par un intervalle de confiance affiché** (par ex. règle empirique de type
Wilson pour une proportion, déjà standard et peu coûteuse à calculer) à côté
de chaque win_rate/edge — c'est ce que la littérature en analyse de
performance recommande à la place d'un seuil binaire arbitraire, et c'est
aussi beaucoup plus lisible et convaincant pour un pro que "n=32 vs n=28". Ce
sera un point de discussion précis à valider avec lui (est-ce qu'il fait
confiance à un edge affiché avec IC à 90%, ou préfère-t-il un seuil dur ?).
C'est le jalon J29 en §7.

**Note complémentaire.** Le format `edge en points de pourcentage signés`
(ex. "+8.1 pts") est un format d'analyste, pas un format de coach. Le
consensus dans les services pro (voir §7 du CLAUDE.md sur TennisViz/analystes
pro cités publiquement) est de préférer les **pourcentages simples avec leur
référence explicite** ("41% habituellement, 49% dans ce contexte") plutôt que
le delta seul — le delta reste utile en interne (tri par impact) mais peut être
relégué à une note technique plutôt qu'à la phrase principale du rapport.

---

## 7. Table de synthèse — mapping complet code → coach

| Élément du code | Terme coach FR | EN | Source | Statut |
|---|---|---|---|---|
| `off_def_band` (4 niveaux) | repoussé / neutre / dans le court / filet | pushed back / neutral / inside the court / at net | GIG/Kovalchik & Reid 2018 (validation conceptuelle, proxy simplifié) | conserver, présenter comme proxy |
| `game_phase` | service / retour / échange fond de court / montée au filet / filet / défense | serving / returning / baseline rallying / approaching / at net / defending | 6 game situations ITF/PTR | conserver, affiner "défense filet adverse" vs "défense fond de court" |
| `skill_type` | coup droit, revers, slice, volée, smash, amorti, lob, approche, passing | forehand, backhand, slice, volley, smash, drop shot, lob, approach, passing shot | vocabulaire standard | conserver tel quel |
| `direction` échange (`fh_side`/`middle`/`bh_side`) | croisé / au centre / long de ligne / décroisé (selon géométrie réelle balle entrante→sortante) | cross-court / down the middle / down-the-line / inside-out | Wardlaw Directionals | reclasser (J25) |
| absence de longueur d'échange | premiers 4 coups / échange 5-8 / échange long 9+ | first 4 shots / 5-8 shot rally / 9+ shot rally | O'Shannessy, Brain Game Tennis | ajouter (J26) |
| `NAMED_PATTERNS` (serve+1, approche→volée...) | Serve+1, Approche-volée, Amorti-lob, Retour agressif-filet, Passing | Serve+1, Approach-volley, Drop-lob, Aggressive return-net, Passing | O'Shannessy (serve+1), vocabulaire standard (reste) | câbler dans le moteur (J-priorité, voir plan) |
| `floor = n≥30` | seuil de fiabilité (à remplacer/compléter par IC) | reliability threshold / confidence interval | O'Donoghue 2007 | calibrer + IC (J29) |
| `edge en points signés` | pourcentage avec sa référence explicite | percentage vs baseline | pratique standard des rapports pro | reformuler l'affichage (J30) |

---

## 8. Plan d'affinement proposé — Phase 4 « validation tennistique » (J25→J31)

> Aucun de ces jalons n'ajoute de fonctionnalité nouvelle : ils reformulent,
> recâblent ou calibrent l'existant pour le rendre lisible et défendable devant
> un professionnel. Chaque jalon référence la source qui le justifie.

### J25 — Reclasser les directions d'échange en vocabulaire Wardlaw (croisé/ligne)
**Fichiers concernés** : `src/models/player_policy.py` (`rally_direction_profile`),
`src/matchup/report.py` (`RALLY_DIR_FR`).
**Action** : dériver croisé/ligne/décroisé depuis (direction du coup reçu ×
direction du coup joué) plutôt que depuis le seul côté visé. Garder l'ancien
`fh_side/middle/bh_side` en `direction_raw` pour rétrocompatibilité des tests.
**Source de validation** : Wardlaw Directionals (§1). **Critère de succès** :
un coup dont la balle reçue et jouée restent du même côté est étiqueté
"croisé" ; un changement de côté est étiqueté "long de ligne"/"décroisé" ; test
de régression sur un point réel connu (ex. échange CD-CD croisé Federer-Nadal).

### J26 — Introduire la longueur d'échange comme axe de lecture du rapport
**Fichiers concernés** : `src/models/sequences.py` (nouvel agrégat), `src/matchup/report.py`
(nouvelle sous-section Bloc 1 "Structure du point").
**Action** : catégoriser chaque point en 0-4 / 5-8 / 9+ coups (`rally_length_bucket`),
reporter la répartition par joueur + la performance (SQ/VACC) par bucket. Ne
change aucun estimateur existant, seulement un regroupement.
**Source de validation** : O'Shannessy, "First 4 Shots" (§5). **Critère de
succès** : rapport affichant "X gagne 55% de ses points en 0-4 coups (n=...),
contre 48% en 9+ coups" pour au moins un matchup réel.

### J27 — Câbler le catalogue de patterns nommés dans le moteur de matchup
**Fichiers concernés** : `src/matchup/engine.py` (`_confront_rally` doit
consommer `sequences.detect_named_patterns`/`extract_pairs` au lieu de
`rally_profile`/`rally_defense` seuls).
**Action** : le Bloc 2/3 "en échange" doit pouvoir afficher "Djokovic exploite
le pattern serve+1 coup droit de Federer" et pas seulement "direction ×
bande". Conserver l'ancien mode direction×bande en repli si le pattern nommé
est sous le plancher.
**Source de validation** : ADR-004 §6 (déjà écrit), O'Shannessy serve+1 (§5).
**Critère de succès** : au moins un pattern nommé apparaît, sourcé (n, edge),
dans un rapport réel de matchup.

### J28 — Séparer "défense fond de court" de "défense contre adversaire au filet"
**Fichiers concernés** : `src/models/player_policy.py` (`_game_phase`).
**Action** : distinguer `defense_fond` (subir en fond de court) de
`defense_vs_filet` (adversaire monté, patient doit passer/lober), en utilisant
`prev_off_def_band` de l'adversaire (déjà disponible, cf. `_skill_type` pour le
passing).
**Source de validation** : les "6 game situations" ITF/PTR distinguent ces
deux réalités (§3). **Critère de succès** : test de contrôle qualité comparant
un échantillon de points "adversaire au filet" vs "adversaire en fond de
court", vérifiant que la nouvelle distinction sépare bien ces deux populations.

### J29 — Remplacer/compléter le seuil plancher fixe par un intervalle de confiance
**Fichiers concernés** : `src/matchup/engine.py` (`displayable`, `_confront_axis`).
**Action** : calculer un intervalle de Wilson (ou équivalent) autour de chaque
`win_rate` reporté ; conserver le plancher `n≥30` comme garde-fou minimal mais
afficher l'IC en plus, pour que le pro juge lui-même de la robustesse plutôt
que de recevoir un seuil binaire opaque.
**Source de validation** : O'Donoghue 2007, Cooper et al. 2007 (§6).
**Critère de succès** : chaque assertion affichée porte un IC ; test vérifiant
que l'IC se resserre avec n croissant sur données synthétiques.

### J30 — Reformuler l'affichage des écarts (`edge`) en langage coach
**Fichiers concernés** : `src/matchup/report.py` (`_format_situations`,
`_format_rally`).
**Action** : la phrase principale doit mener avec les deux pourcentages
("41% habituellement → 49% dans ce contexte"), l'edge signé passant en
information secondaire entre parenthèses.
**Source de validation** : pratique des rapports pro (retours d'expérience
publics des services d'analyse type Brain Game Tennis/TennisViz, cf. §6).
**Critère de succès** : relecture à blanc du rapport par une personne non
technique (toi), sans avoir besoin d'expliquer ce qu'est un "edge en points".

### J31 — Document de validation face-value (jeu de matchups de référence)
**Fichiers concernés** : nouveau `docs/VALIDATION.md` + script
`scripts/validation_matchups.py`.
**Action** : générer les rapports pour 2-3 matchups dont les tendances sont
publiquement documentées par des analystes reconnus (ex. patterns Djokovic
retour, Alcaraz amorti, cf. sources Brain Game Tennis publiques), et
consigner si `ten` retrouve ces patterns connus. Ce n'est pas une preuve
statistique, mais un test de cohérence de façade avant de montrer le rapport
au pro.
**Source de validation** : bonnes pratiques de validation qualitative en
analyse de performance (triangulation avec des sources expertes externes).
**Critère de succès** : document court, 2-3 pages, listant pour chaque
matchup test : pattern attendu (source publique) vs pattern trouvé par `ten`.

---

## Références consolidées de ce document

- Wardlaw, P. — *Wardlaw Directionals*. https://mytennistools.com/wardlaw-directionals-paul-wardlaw/
- Feel Tennis — *Cross Court and Down The Line*. https://www.feeltennis.net/cross-court-down-the-line/
- O'Shannessy, C. — Brain Game Tennis, *The First 4 Shots*. https://braingametennis.com/the-first-4-shots/
- TargetBound — *The Serve Plus One in Tennis*. https://targetboundsports.com/en/serve-plus-one
- Kovalchik, S. & Reid, M. (2018). *A shot taxonomy in the era of tracking data
  in professional tennis*. Journal of Sports Sciences, 36(18), 2096–2104.
  https://doi.org/10.1080/02640414.2018.1438094
- 6 situations de jeu (ITF/PTR, présentation standard) :
  https://www.streetdirectory.com/travel_guide/205623/recreation_and_sports/the_6_game_situations_in_tennis.html
- O'Donoghue, P. (2007). *Reliability issues in performance analysis*. Int. J.
  Perform. Anal. Sport, 7(1), 35-48.
- Cooper, S.-M., Hughes, M., O'Donoghue, P., & Nevill, A. (2007). *A simple
  statistical method for assessing the reliability of data entered into sport
  performance analysis systems*. Int. J. Perform. Anal. Sport, 7, 87–109.
