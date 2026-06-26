# Matchups — rapports pré-match

Ce dossier contient un rapport tactique pré-match en **3 blocs** pour chaque
matchup possible entre les **10 joueurs disponibles** (paires ordonnées X vs Y,
où X est le joueur préparé et Y l'adversaire) — soit **90 matchups**.

## Structure

```
matchup/
  <X>_vs_<Y>/
    report.md        # rapport 3 blocs (Bloc 1 profil de Y, Bloc 2 exploitation, Bloc 3 risques)
  _summary.csv       # agrégats par matchup (zones d'exploitation, edge, impact)
  _player_stats.csv  # agrégats par joueur (retour, prévisibilité, pression)
```

## Génération

Produit par le pipeline Phase 2 : `PlayerModel` (J11) → moteur matchup (J12) →
générateur de rapport (J13). Échantillon de 2500 matchs ; joueurs avec ≥ 600
services. Chaque assertion du rapport est sourcée (métrique + taille d'échantillon).

## Analyse transversale

Les conclusions tactiques agrégées sur les 90 matchups (vulnérabilité du 2e
service corps, hiérarchie des retourneurs, comportement sous pression, etc.) sont
détaillées dans **`../report.txt`** (section D — Conclusions tactiques).

> Données : Match Charting Project (Jeff Sackmann), licence CC-BY-NC-SA —
> usage POC non commercial.
