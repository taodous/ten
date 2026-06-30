# NOTATION MCP — schéma, codes, grille, structures

> Référence technique pour le parsing du Match Charting Project et les structures
> internes du projet. Lire avant tout travail sur `loader.py`/`encoder.py`.

## Schéma brut du fichier `-points-` (14 colonnes)

| Colonne | Description |
|---------|-------------|
| `match_id` | Identifiant unique du match |
| `Pt` | Numéro du point dans le match (commence à 1) |
| `Set1 / Set2` | Sets gagnés par Player1 / Player2 |
| `Gm1 / Gm2` | Jeux gagnés dans le set actuel |
| `Pts` | Score du jeu en cours (ex : "30-15") |
| `Gm#` | Numéro du jeu dans le set |
| `TbSet` | `1` si le set se décide au tie-break |
| `Svr` | `1` si Player1 sert, `2` sinon |
| `1st` | Séquence de codes : 1er service + échange |
| `2nd` | Séquence de codes : 2e service si applicable |
| `Notes` | Annotations libres du charter |
| `PtWinner` | `1` si Player1 gagne le point, `2` sinon |

## Champs dérivés (à CALCULER, absents du CSV brut)

| Champ | Source |
|-------|--------|
| `Ret` | déduit de `Svr` |
| `1stIn` | présence/forme du code dans `1st` |
| `isAce`, `isDouble`, `isUnret` | codes d'issue de `1st`/`2nd` |
| `isRallyWinner`, `isForced`, `isUnforced` | codes d'issue (`#`, `x`, `@`) |
| `isSvrWinner` | `PtWinner` vs `Svr` |
| `rallyCount` | longueur de la séquence décodée |
| `TB?` | déduit du score / `TbSet` |

## Codes de séquence (`1st` / `2nd`)

Séquences brutes de codes. Exemples :
- `4` = ace côté T
- `6` = double faute
- `f28@f35n` = service entré + CD croisé + revers croisé + filet

**Type de coup** : `f` forehand · `b` backhand · `r` return · `s` serve ·
`v` volley · `o` overhead (smash) · `u` lob · `z` drop shot.

**Direction** (après le type) : `1` côté CD du frappeur · `2` centre ·
`3` côté revers · `4`/`5`/`6` = variantes profondes.

**Issue** : `@` erreur non-forcée · `#` winner · `n` filet · `w` out large ·
`d` out long · `x` erreur forcée.

> ⚠️ La notation complète et faisant autorité est dans
> `data/raw/mcp/data_dictionary.txt`. Les codes ci-dessus sont un résumé.
> Pour la Phase 3, les types `v`/`o`/`u`/`z` et les marqueurs d'approche (`+`)
> deviennent centraux (taxonomie de palette, ADR-004) : les lire finement.

## Grille tactique du court

Origine = centre géométrique. x = largeur (positif = côté déuce pour droitier),
y = longueur (positif = fond de court du frappeur).

### Zones de jeu (17 par demi-court)

| Profondeur | Z1 (CD large) | Z2 (CD mil.) | Z3 (Centre) | Z4 (Rv mil.) | Z5 (Rv large) |
|-----------|--------------|-------------|------------|-------------|--------------|
| **D+** (montée) | 1+ | 2+ | 3+ | 4+ | 5+ |
| **D1** (<6.4m filet) | 11 | 12 | 13 | 14 | 15 |
| **D2** (milieu) | 21 | 22 | 23 | 24 | 25 |
| **D3** (<1m fond) | 31 | 32 | 33 | 34 | 35 |
| **D0** (derrière fond) | 01 | 02 | 03 | 04 | 05 |

### Zones de service

| Côté | T (centre) | B (corps) | W (large) |
|------|-----------|----------|----------|
| Déuce | T_D | B_D | W_D |
| Avantage | T_A | B_A | W_A |

## Structures internes

### État
```python
state = {
    "set1": int, "set2": int,        # sets gagnés Player1 / Player2
    "gm1": int, "gm2": int,          # jeux dans le set actuel
    "pts": str,                      # "30-15", "Deuce", "Ad-40"
    "server": int,                   # 1 ou 2
    "is_tiebreak": bool,
    "rally_index": int,              # 0 = service
    "phase": str,                    # "serve", "return", "rally"
    # optionnel / Phase 3 :
    "zone_striker": str, "zone_opponent": str,
    "shot_type": str,                # f, b, r, s, v, o, u, z
    "off_def_band": str,             # repoussé / neutre / dans le court / filet (ADR-004)
}
```

### Action
```python
action = {
    "shot_type": str,                # f, b, r, s, v, o, u, z
    "direction": int,                # 1 (CD), 2 (centre), 3 (revers)
    "depth": str,                    # D1, D2, D3
    "target_zone": str,
}
```