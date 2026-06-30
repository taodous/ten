# FONDATIONS SCIENTIFIQUES

> Cadres théoriques et formules de référence. Voir `docs/ADR.md` pour les choix
> d'implémentation qui en découlent.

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
| Sackmann, J., Match Charting Project | Source de données |