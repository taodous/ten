# DÉCISIONS D'ARCHITECTURE (ADR)

> Décisions structurantes et leur justification. Complète la roadmap sans la
> remplacer (jalons opérationnels dans `TODO.md`).

## ADR-001 — Shot_IQ / VACC estimés sur MCP, sans tracking (juin 2026)

**Statut** : ACCEPTÉE. S'applique à Phase 1+ et conditionne Phases 0→3.

**Contexte.** Le découpage `SQ_t = Shot_IQ_t + VACC_t` supposait deux sources :
`pi_p` pour la décision et des coordonnées (x,y) + cinématique pour l'exécution.

**Décision.** POC et Phases 1–3 reposent **exclusivement sur le MCP**, sans
dépendance au tracking :
- **Shot_IQ (décision)** estimé sur le volume MCP complet :
  `Shot_IQ_t = max_{a ∈ support(pi_p)} V(a|s) − V(a_chosen|s)`. Aucun tracking requis.
- **VACC (exécution)** estimé **par résidu** : `VACC_t = SQ_t − Shot_IQ_t`.

**Justification.** (1) La contribution différenciante porte sur la décision,
mesurable sur MCP. (2) Aucune source libre de coordonnées à grande échelle. (3)
L'annotation manuelle n'est pas viable en volume. (4) La thèse « séparer dégradation
de décision et d'exécution sous pression » se démontre via le comportement comparé de
Shot_IQ et du résidu.

**Limite assumée.** Le VACC-résidu absorbe le bruit d'estimation de V(a|s) et la
granularité grossière de l'espace d'action MCP → proxy, à présenter comme tel.
Deux pièges à neutraliser : **fuite** (issue du coup ∉ valeur de l'action → CV par
match) ; **sélection** (max sur support de `pi_p` seul, jamais l'espace théorique).

## ADR-002 — Pipeline Computer Vision : différé, backlog produit (juin 2026)

**Statut** : ACCEPTÉE (différé). Réévaluation Phase 3/4.

**Décision.** Pipeline de tracking de balle par vision conservé au backlog, hors
chemin critique. Architecture cible : TrackNetV3 (détection balle) + homographie du
court (pixels → mètres) + vitesse par Δposition/Δt. Hauteur/z non résoluble en
monovue. Jointure coup-à-coup vidéo ↔ MCP.

**Rôle attendu.** Validation externe du VACC-résidu sur un échantillon ciblé (une
finale suffit) : vérifier que le résidu corrèle avec un VACC mesuré. Aucun volume
requis.

**Justification du report.** Construire l'outil de validation avant la chose à valider
inverserait l'ordre logique. Chantier d'ingénierie vidéo lourd, retour faible tant que
le POC n'est pas établi.

**Note produit.** Le tracking est jugé nécessaire à la conviction commerciale →
prérequis probable de Phase 4 (produit), pas du POC. À rapprocher de la contrainte de
licence (MCP CC-BY-NC-SA) qui impose de toute façon de sourcer des données
commercialisables en Phase produit.

## ADR-003 — Valeur de retour conditionnée au profil du serveur (juin 2026)

**Statut** : ACCEPTÉE. Intégrée à l'enrichissement Phase 3.

**Contexte.** La force de retour de Y était estimée comme moyenne de population
(P(gagne | direction subie)), sans tenir compte de QUI sert.

**Décision.** La valeur de retour doit être conditionnée au **profil du serveur
spécifique** (sa distribution de directions/vitesses/contexte), pas à la moyenne de
population, dès que l'échantillon le permet (sinon repli vers la population, cf.
ADR-005 repli hiérarchique).

**Justification.** Un bon retourneur face à un gros serveur ≠ face à un serveur moyen.
La pertinence du Bloc 2/3 dépend de cette conditionnalité.

## ADR-004 — Analyse tactique globale : palette, axe off/déf, séquences (juin 2026)

**Statut** : ACCEPTÉE. Cœur de la Phase 3.

**Contexte.** Le moteur matchup (J12) ne croise que service ↔ retour. Le besoin réel
est une **analyse tactique globale** révélant les failles du jeu adverse en échange.

**Décisions.**

1. **Axe offensif/défensif.** Concept : 0 à la baseline, croissant vers le filet,
   décroissant derrière (idée d'un score par mètre). Implémentation POC : **bandes
   ordinales** (ex. `repoussé` / `neutre` / `dans le court` / `filet`) reconstruites
   depuis les indices MCP (marqueurs d'approche `+`, volées `v`/`z`, profondeur du coup
   précédent…). **Pas** de valeur métrique continue — réservée au tracking (ADR-002).

2. **Taxonomie de palette tennistique.** Au-delà de CD/revers de fond, catégoriser les
   composantes du jeu :
   - **Phase de jeu** : défense · neutre · construction/agression · transition
     (approche) · filet.
   - **Type de coup / compétence** : CD de fond · revers de fond · slice · volée
     (CD/revers) · smash · amorti · lob · coup d'approche · passing shot · retour.
   Extraite depuis les codes MCP de type de coup et le contexte de séquence.

3. **Unité d'analyse = la séquence, pas le coup isolé** (un coup isolé est trop
   bruité). Fenêtre atomique = **paire (coup_t → coup_t+1)** ; extension à des triplets
   seulement quand l'échantillon le permet.

4. **Conditionnement contextuel complet** : importance du point (haute/basse) × phase
   du point × côté, croisé avec zone d'origine et bande off/déf. Soumis au repli
   hiérarchique (ADR-005) et au seuil plancher.

5. **Shot_IQ/VACC à tous les niveaux** : stockés par coup ET agrégés sur la séquence
   (somme des Δv). Décomposition décision/exécution conservée à chaque niveau (ADR-001).

6. **Détection de patterns hybride** : catalogue de patterns nommés (serve+1,
   approche→volée, amortie→lob, retour agressif→prise de filet, passing…) **plus**
   détection libre de n-grammes émergents (zone+type+phase), nommés a posteriori.

7. **Symétrie X/Y** : la palette et les séquences alimentent à la fois le Bloc 2
   (exploiter Y) et le Bloc 3 (risques de X), comme le couple service/retour actuel.

**Ancrage de la valeur.** La valeur d'une séquence reste ancrée sur `striker_won`
(P(le frappeur gagne le point) — solution déjà en place dans `action_value.py`), via
`rally_value_events` au **contexte enrichi** (zone, phase, bande off/déf, importance).
On n'introduit PAS de proxy « coup n+1 » : l'estimateur existant suffit, il faut
seulement élargir son contexte.

## ADR-005 — Repli hiérarchique de contexte + seuil plancher (juin 2026)

**Statut** : ACCEPTÉE. Conditionne la fiabilité de la Phase 3.

**Contexte.** Le conditionnement complet (importance × phase × côté × zone × paire de
coups) fragmente fortement les échantillons. C'est la cause mécanique du bug de
cellules dupliquées (J16).

**Décisions.**

1. **Repli hiérarchique.** Pour chaque séquence, tenter le contexte complet ; si
   `n < seuil`, retomber automatiquement sur un contexte plus grossier (p. ex.
   importance × phase, puis phase seule, puis global) plutôt que de jeter la séquence.
   Réutiliser le mécanisme de shrinkage cellule→contexte→global déjà présent dans
   `ActionValueModel` (paramètres `alpha`/`beta`) plutôt que d'en réécrire un.

2. **Seuil plancher strict.** Une séquence/assertion n'est **reportée** que si son
   effectif au niveau de contexte retenu dépasse un plancher cohérent (point de départ
   proposé : `n ≥ 30` occurrences ; à calibrer empiriquement, ≥ le `min_serve=20`
   actuel du service car les contextes d'échange sont plus rares). En-dessous, la
   séquence est conservée pour l'agrégation mais non affichée dans le rapport.

**Justification.** Préserve les patterns rares (via repli) tout en garantissant qu'aucune
assertion affichée ne repose sur un échantillon trop faible — exigence déjà flaggée
(« robustness thresholds à définir avant génération de rapport »).

### §3 — `n≥30` justifié par une marge d'erreur ciblée (J36, juillet 2026)

**Constat initial** (`docs/MATH_RIGOR.md` §3) : `n≥30` était un chiffre rond,
jamais calibré contre une marge d'erreur explicite malgré l'intention affichée
ci-dessus (« à calibrer empiriquement »).

**Calcul** (réutilise `wilson_interval`, J34). Demi-largeur de l'IC de Wilson à
90% de confiance, `n=30`, sur la plage de `win_rate` typiquement observée dans
`ten` (0.30–0.70, cellules de service et d'échange) :

| `win_rate` | 0.30 | 0.40 | 0.50 (pire cas) | 0.60 | 0.70 |
|---|---|---|---|---|---|
| demi-largeur IC90% à n=30 | ±13.3 pts | ±14.1 pts | ±14.4 pts | ±14.1 pts | ±13.3 pts |

**Conclusion : `n≥30` garantit une demi-largeur d'IC Wilson d'au plus ≈±14.4
points à 90% de confiance dans le régime de `win_rate` observé chez `ten`** —
sous la barre de ±15 points visée en §3 de `MATH_RIGOR.md`. C'est une marge
acceptable pour lire une SEULE proportion (`value_win_rate` ou
`value_baseline`) ; le plancher est **conservé à 30**, pas relevé (voir table
`n` → marge : n=20 donne ±17.3 pts, n=50 donne ±11.3 pts — 30 est le point où
la marge repasse sous ±15 pts sans sur-filtrer les contextes d'échange, plus
rares que le service).

**Nuance importante, découverte à J35** : ce plancher borne la précision
d'UNE proportion, pas celle de `edge` = (win−base)−(pop_win−pop_base), une
différence-de-différences de QUATRE proportions dont les incertitudes se
composent. Sur le rapport réel Djokovic vs Federer (400 matchs), 18 des 19
assertions passant le plancher `n≥30` avaient en réalité un IC bootstrap sur
`edge` contenant 0 (`bootstrap_edge_ci`, J35) — le plancher filtre bien le
bruit sur CHAQUE proportion individuelle, mais ne garantit RIEN sur la
significativité de leur combinaison. D'où la répartition des rôles : `n≥30`
reste le filtre d'AFFICHAGE (une assertion sous ce seuil n'est jamais montrée,
quel que soit son edge) ; `edge_significant` (J35) est le filtre de LECTURE
(un edge affiché mais non significatif est annoté, pas cité comme un avantage
certain). Les deux sont nécessaires, aucun ne remplace l'autre.

## ADR-006 — I(s) continu et catégories de pression discrètes cohabitent (juillet 2026)

**Statut** : ACCEPTÉE. Formalise le branchement de l'importance dans le pipeline (J32).

**Contexte.** La pression était jusqu'ici exposée par des drapeaux binaires lisibles
par un coach (`break_point`, `is_tiebreak`, `high_pressure` — `shot_quality.point_pressure`).
En parallèle, le modèle de Markov fournit `I(s)` (`markov.point_importance`), une mesure
**continue** de l'enjeu qui ordonne finement TOUS les points. Deux questions se posaient :
faut-il remplacer les drapeaux par I(s) ? Et comment déclarer un point « important » sans
seuil arbitraire ?

**Décisions.**

1. **Cohabitation, pas de remplacement.** `I(s)` s'ajoute **en plus** des drapeaux
   discrets ; ceux-ci restent inchangés (non-régression testée). Les catégories restent
   la lecture « coach » (un break point est un break point) ; I(s) est la lecture
   quantitative (pondération des métriques, terciles de pression, tri des situations).
   `point_importance` apparaît désormais dans la sortie de `point_pressure`.

2. **Seuil empirique, pas absolu.** `is_high_importance` = point au-dessus du **75e
   percentile de la distribution observée** de I(s) (`tag_pressure_points`), et non un
   seuil fixe (`HIGH_IMPORTANCE_THRESHOLD=0.05` retiré). Aligné sur l'analyse
   notationnelle (O'Donoghue 2007, `docs/SCIENCE.md`) : préférer un contrôle empirique
   de la distribution à un seuil choisi a priori. `pressure_effect` compare les métriques
   Shot_IQ/VACC/SQ par **tercile** d'importance pour la même raison.

3. **Source unique du solveur.** Toute évaluation de I(s) passe par
   `markov.point_importance` (mémoïsé) ; `importance.py` et `shot_quality.py` délèguent,
   ne dupliquent jamais le solveur V(s)/I(s) (cohérent ADR-001, anti-fuite).

**Justification.** Garde la lisibilité coach tout en débloquant une pondération continue
des métriques par l'enjeu, sans introduire de seuil magique ni de second solveur.
## ADR-007 — `edge` est une différence-de-différences : shrinkage + affichage à deux niveaux (juillet 2026)

**Statut** : PARTIELLEMENT IMPLÉMENTÉE (point 1 livré à J39, raffiné à J40 —
ancrage joueur→population, dé-biais exact restauré ; points 2/3 en attente).
Fait suite à la découverte J35 (voir ADR-005 §3) : 18/19 assertions
du rapport Djokovic vs Federer, toutes au-dessus du plancher `n≥30`, avaient un
IC bootstrap sur `edge` contenant 0.

**Contexte.** `edge = (win − base) − (pop_win − pop_base)` combine 4
proportions estimées indépendamment. En supposant ces erreurs à peu près
indépendantes, la règle d'addition des variances implique que l'incertitude
de `edge` est mécaniquement plus large que celle de chacun de ses termes
pris isolément — jusqu'à ±25-30 points quand une seule proportion porte déjà
±14.4 points à `n=30` (ADR-005 §3). Ce n'est pas un défaut de calcul : c'est
une conséquence arithmétique de la définition de `edge`, retenue à J16 pour
de bonnes raisons (nettoyer le biais de population). Détail quantifié dans
`docs/EDGE_RELIABILITY.md`.

**Décisions.**

1. **Réduire la variance par shrinkage (J39)**, en réutilisant
   `ActionValueModel` (déjà calibré à J37, Efron & Morris 1975) pour estimer
   `win`/`base`/`pop_win`/`pop_base` au lieu de ratios bruts par cellule,
   avant de bootstrapper. Vérifier que le nombre d'edges significatifs
   augmente sans aplatir artificiellement les écarts tactiques réels.

   **Implémenté (J39, 2026-07-03).** `ActionValueModel.fit_cells` régularise les
   4 proportions depuis les cellules déjà agrégées (cellule→contexte→global,
   `alpha=20`/`beta=50`) ; `_confront_axis` calcule `edge` sur ces valeurs
   shrinkées et `bootstrap_edge_ci(..., shrink=...)` ré-applique le shrinkage à
   chaque tirage (la variance d'une proportion passe de `p̂(1−p̂)/n` à
   `n·p̂(1−p̂)/(n+force)²`). Les ratios BRUTS restent affichés (Wilson, J34/J38).
   Résultat chiffré, Djokovic vs Federer, 400 matchs, mêmes conditions que J35 :
   **edges significatifs 1 → 2** (avant : seul `ad/2nd T`, +14.0 pts, survivait ;
   après : `ad/2nd T` +11.9 pts [IC 90% +3.8/+20.6] ET `deuce/2nd wide` +8.0 pts
   [IC +0.2/+16.0] passent). Critère « augmente strictement » ✅, sans
   aplatissement : les écarts tactiques réels restent lisibles (ex. win shrinké
   0.63 vs baseline 0.52). **Effet secondaire assumé** : le dé-biais structurel
   n'est plus une soustraction EXACTE (la cellule joueur, plus petite, est tirée
   plus fort que la population) → un motif purement structurel laisse un résidu
   d'edge des deux signes de l'ordre de ±1-2 pts au lieu de 0 pile. Ce résidu est
   petit et NON significatif (son IC bootstrap contient 0), donc jamais lu comme
   un constat robuste — la significativité (J35), pas le signe de `edge`, est
   désormais le garde-fou contre la survente. Le second edge « significatif »
   (`deuce/2nd wide`, IC borne basse +0.2 pt) est marginal : à surveiller si le
   contrôle des comparaisons multiples (§1, Benjamini-Hochberg) est ajouté.

   **Raffiné (J40, 2026-07-03) — ancrage joueur→population, dé-biais exact
   restauré.** L'effet secondaire ci-dessus (résidu structurel des deux signes)
   venait du choix d'ancrage « self » : joueur tiré vers SES moyennes, population
   vers les SIENNES, chacune à sa propre force → pas de compensation algébrique.
   Le mode « pop » (nouveau défaut, `shrink_mode="pop"`) ancre au contraire le
   JOUEUR vers la POPULATION (`win`→`pop_win`, `base`→`pop_base`) et fige la
   population comme référence non ré-échantillonnée. Un motif purement structurel
   (joueur = population) redonne alors `edge = 0` EXACTEMENT — au point ET à chaque
   tirage bootstrap : `win_s = (n·pop_win + α·pop_win)/(n+α) = pop_win`. La
   garantie J16 est ainsi restaurée SANS perdre la réduction de variance.
   Vérification (Djokovic vs Federer, mêmes modèles, self vs pop côte à côte) :
   nombre d'edges significatifs **inchangé** (pop n'ajoute pas de signal sur
   données réelles — sur vraies cellules `n≫α`, self≈pop) et **aucun
   aplatissement** ; sur un motif structurel synthétique, l'edge passe de −0.0163
   (self) à **+0.000000** (pop). Compromis assumé : en mode « pop » l'IC ignore
   formellement l'incertitude d'échantillonnage de la population (traitée comme
   fixe) — défendable car sa taille est 10-50× celle de la cellule joueur, sa
   variance étant négligeable. Le mode « self » reste disponible via
   `shrink_mode="self"`. Le garde-fou reste la significativité (J35).

2. **Séparer l'affichage en deux niveaux (J38)** : une section "constats
   robustes" (`edge_significant=True` uniquement) mise en avant, et une
   section "tendances à confirmer" pour le reste — sans supprimer
   l'information non significative, seulement sans l'afficher au même niveau
   de certitude.

3. **Chaque nouvelle subdivision de contexte (plan J25-J31, vocabulaire
   coach) doit être testée pour son effet sur le nombre d'assertions
   significatives** avant d'être adoptée, puisqu'elle réduit mécaniquement
   `n` par cellule et peut aggraver le problème diagnostiqué ici.

**Justification.** Corrige à la source (variance) plutôt que seulement à
l'affichage (annotation), tout en restant honnête pendant la transition :
le rapport ne doit jamais présenter un edge non significatif comme un
avantage certain, ni cacher l'information incertaine dont dispose déjà le
pipeline.