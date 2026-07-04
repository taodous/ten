# ADR-008 — Référence « joueur idéal » : le matchup en deux étapes (V2)

> **Statut** : PROPOSÉE (ouvre la **version 2** du projet). N'est PAS implémentée.
> À insérer dans `docs/ADR.md` à la suite d'ADR-007 une fois validée.
> **Prérequis** : V1 finalisée (J0→J40, 190 tests, dernier commit sur `main`).
> Aucune modification de la V1 : la V2 se construit par-dessus, en ajout.

---

## 1. Contexte — ce que fait la V1, et la marche qu'il lui manque

La V1 produit un rapport pré-match en confrontant **directement** deux joueurs :
le moteur (`engine.py`, `_confront_axis`) croise les tendances du serveur Y avec
la capacité de retour de X, et calcule un `edge` en **différence-de-différences
contre la population** (`edge = (win − base) − (pop_win − pop_base)`, J16). La
population n'y joue qu'un rôle de **dé-biais statistique** : elle nettoie le biais
structurel (p. ex. le corps est puni par tout le monde), elle ne représente pas un
adversaire de référence.

Il manque une étape que le raisonnement d'un coach fait naturellement : **évaluer
d'abord la faille d'un joueur dans l'absolu** — « où Y décide-t-il moins bien que
ce qu'il faudrait, indépendamment de qui il affronte ? » — **puis** seulement
croiser cette faille avec les forces spécifiques du joueur coaché X. La V1 saute la
première marche et confronte tout de suite X à Y.

## 2. Décision — introduire une référence « joueur idéal » et un matchup en deux temps

### 2.1 Le joueur idéal `π*` — définition

Le **joueur idéal** n'est PAS le joueur au meilleur bilan, ni une compilation brute
des tendances les plus gagnantes. C'est une **politique de référence** `π*(a|s)`
qui, dans chaque situation `s`, met sa masse de probabilité sur l'action (ou la
distribution d'actions) de **plus haute valeur `V(a|s)`** — la valeur d'action
déjà estimée, shrinkée et anti-fuite de la V1 (`ActionValueModel`, J8/J19/J37).

Formellement, pour rester réaliste (cf. §4, piège Newton/Aslam) :

```
π*(·|s) = softmax_a ( V(a|s) / τ )   restreint au support observé en population
```

- **Ancré sur `V(a|s)` shrinké**, jamais sur un comptage brut `k/n` par cellule.
- **Restreint au support de population** dans `s` : on n'autorise que des actions
  réellement jouées par des pros dans ce contexte (pas d'action théorique fantôme).
- **Température `τ`** : `τ→0` donne l'idéal « dur » (argmax, style MDP `π*`),
  `τ` fini donne un idéal « adouci » qui garde une distribution plausible. Défaut
  proposé : `τ` fini, calibré pour que `π*` reste dans l'enveloppe des politiques
  réelles (critère de réalisme, §6).

### 2.2 Écart au joueur idéal `gap*` — la faille dans l'absolu

Pour un joueur P dans un contexte `s`, on définit son **écart à l'idéal** :

```
gap*_P(s) = V(π*(·|s) | s) − V(π_P(·|s) | s)
```

soit la valeur qu'un décideur idéal capterait dans `s` moins celle que P capte
avec sa politique réelle `π_P` (behavioral cloning, J7). C'est un **Shot_IQ
agrégé au niveau politique** : positif = P laisse de la valeur sur la table dans
`s` ; ≈ 0 = P y décide déjà quasi optimalement. `gap*` est calculable **par
joueur seul**, sans adversaire — c'est le point clé.

> **Cohérence avec la V1.** `gap*` est la version « politique/contexte » du
> `Shot_IQ` déjà défini par coup à J9 (`max_a V(a|s) − V(a_chosen|s)`, ADR-001).
> On ne crée pas une métrique concurrente : on **agrège** Shot_IQ au niveau d'un
> profil de référence, pour en faire un objet affichable et comparable.

### 2.3 Matchup en deux étapes

Le moteur V2 procède en deux temps explicites, remplaçant la confrontation directe
unique de la V1 :

1. **Étape A — Diagnostic absolu de Y.** Calculer `gap*_Y(s)` sur tous les
   contextes `s` (service ET échange, via le moteur générique J23). Les contextes
   à `gap*` élevé et `n` suffisant sont les **failles candidates** de Y — établies
   sans référence à X.

2. **Étape B — Croisement avec les forces de X.** Pour chaque faille candidate de
   Y, mesurer si **X est précisément outillé pour l'exploiter** (sa force de retour
   / sa capacité dans le contexte symétrique). L'`edge` final combine
   `gap*_Y(s)` (Y décide mal ici) **et** la force de X dans `s` — au lieu de la
   seule différence de proportions actuelle.

Le Bloc 3 (risques de X) est le miroir exact : `gap*_X(s)` croisé avec les forces
de Y.

## 3. Ce que ça change vs la V1 (et ce que ça ne change pas)

**Change** : une nouvelle brique `π*` / `gap*` ; un moteur de matchup en deux
étapes ; un troisième terme (`gap*`) dans la logique d'`edge`, en plus du dé-biais
population existant.

**Ne change pas** : `V(a|s)` (J8/J19/J37), `π_p` (J7), le Markov `V(s)`/`I(s)`
(J3), Shot_IQ/VACC par coup (J9/J10), le shrinkage et l'ancrage population
(J39/J40), les IC Wilson et le bootstrap (J34/J35). **La V2 réutilise tout ça
tel quel.** `π*` se pose au-dessus de `V(a|s)`, `gap*` au-dessus de Shot_IQ.

## 4. Piège central à neutraliser — l'idéal irréaliste (Newton & Aslam 2006)

Le rapport 2110.01527 (§5.2, §5.5) documente que la politique optimale « dure »
`π*` d'un MDP tennis est **irréaliste** : en supposant une exécution parfaite à
chaque coup, elle converge vers des états rares à valeur quasi certaine et
**exploite le bruit d'échantillonnage** des probabilités de transition. Un « joueur
idéal » défini comme argmax brut hériterait exactement de ce défaut.

**Neutralisation (obligatoire, sinon la V2 hallucine des failles) :**

- **Jamais de comptage brut.** `π*` est ancré sur `V(a|s)` **shrinké** (J37), pas
  sur des ratios `k/n` par cellule — ce qui coupe l'exploitation du bruit à la
  source.
- **Support de population.** `π*` ne peut choisir que des actions réellement
  observées dans `s` : pas d'état-cible fantôme jamais visité en vrai.
- **Idéal adouci par défaut** (`τ` fini) : `π*` reste une distribution plausible,
  pas un dirac sur l'action la plus flatteuse du bruit.
- **`gap*` soumis aux mêmes garde-fous que `edge`** : plancher `n≥30` (ADR-005),
  repli hiérarchique de contexte (ADR-005), et IC bootstrap avant d'affirmer
  qu'une faille est robuste (J35). Une faille `gap*` non significative est une
  *tendance à confirmer*, pas un constat.

## 5. Piège structurel — ne pas ré-estimer l'idéal par matchup

`π*` et les valeurs de population **doivent être précalculés une seule fois sur le
dataset poolé** (~1.28M points), comme `MatchupReferences` (J11) l'est déjà, et
traités comme **référence fixe** — exactement l'ancrage `shrink_mode="pop"` de J40
où la population est figée et non ré-échantillonnée.

Réestimer `π*` à l'intérieur de chaque matchup ré-introduirait de l'incertitude
là où J40 vient précisément de la retirer, et **aggraverait** le problème de
variance d'`edge` diagnostiqué dans `EDGE_RELIABILITY.md` (on ajouterait un
terme estimé de plus). La règle : **X et Y sont estimés par matchup ; `π*` et la
population, jamais.**

## 6. Critères de succès de l'ADR (à vérifier à l'implémentation)

1. **Réalisme de `π*`** : la valeur `V(π*)` moyenne reste dans l'enveloppe des
   politiques réelles (pas le saut « ×2 » irréaliste du MDP dur de Newton & Aslam) ;
   `τ` est calibré pour ça.
2. **`gap*` non circulaire** : `gap*_P(s) ≥ 0` partout (P ne peut pas battre
   l'idéal), et `= 0` quand `π_P` met déjà sa masse sur les actions de plus haute
   `V(a|s)` — même contrôle que Shot_IQ à J9.
3. **Pas de régression de significativité** : sur le cas de référence Djokovic vs
   Federer (400 matchs), le matchup deux-étapes ne produit pas MOINS de constats
   robustes que la V1, et les failles `gap*` affichées passent le bootstrap.
4. **Cohérence descendante** : `gap*` agrégé redonne, en moyenne pondérée, le
   Shot_IQ par coup de la V1 (test de réconciliation).

## 7. Alternatives écartées

- **Idéal = meilleur bilan réel (joueur au plus haut win%)** : capture le talent
  global, pas la qualité de décision par situation ; et dépend de l'échantillon
  MCP (biais de sélection). Écarté.
- **Idéal = argmax dur de `V(a|s)`** : le piège Newton/Aslam §4. Écarté au profit
  du softmax sur support (`τ` fini).
- **Garder la confrontation directe V1 et n'ajouter que du texte** : ne fournit pas
  le diagnostic absolu de Y qui est la valeur ajoutée de l'idée. Écarté.

## 8. Références

- Newton, P. K. & Aslam, K. (2006) ; **2110.01527** §5.2–5.5 (irréalisme de la
  politique optimale dure, exploitation du bruit d'échantillonnage).
- Efron, B. & Morris, C. (1975) — shrinkage, déjà au cœur de `V(a|s)` (J37).
- V1 interne : ADR-001 (Shot_IQ/VACC sur MCP), ADR-004 (analyse tactique
  globale), ADR-005 (repli + plancher), ADR-007 / J40 (ancrage population figée).
