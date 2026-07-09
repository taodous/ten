---
version: "alpha"
name: "Tactical Glass Brutalism"
description: >
  Système visuel du site de matchups tennis pré-match. Fusion délibérée de deux
  langages : structure BRUTALISTE (bords francs, ombres dures, typo massive) pour
  le chrome d'interface, et surfaces GLASS (flou, translucidité, coins arrondis)
  pour les contenus — le rapport tactique et ses heatmaps. La rampe de données
  (heatmaps, statuts) suit la méthode `dataviz` : un hue séquentiel unique,
  validé (bandes de luminosité + contraste), jamais une palette arc-en-ciel.
colors:
  bg-void: "#0d0d0d"
  bg-plane: "#0d0d0d"
  ink-primary: "#ffffff"
  ink-secondary: "#c3c2b7"
  ink-muted: "#898781"
  border-hairline: "rgba(255,255,255,0.12)"
  glass-surface: "rgba(17,19,17,0.55)"
  glass-surface-strong: "rgba(13,15,13,0.72)"
  glass-border: "rgba(255,255,255,0.16)"
  accent-lime: "#c8ff4d"
  accent-lime-ink: "#0b0f06"
  accent-clay: "#ff7a45"
  accent-good: "#0ca30c"
  accent-critical: "#d03b3b"
  seq-100: "#cde2fb"
  seq-250: "#86b6ef"
  seq-400: "#3987e5"
  seq-550: "#1c5cab"
  seq-700: "#0d366b"
typography:
  display:
    fontFamily: "'Archivo Black', 'Arial Black', system-ui, sans-serif"
    fontWeight: 900
    letterSpacing: "-0.02em"
  body:
    fontFamily: "'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif"
    fontWeight: 400
    lineHeight: 1.55
  mono:
    fontFamily: "'JetBrains Mono', ui-monospace, 'SF Mono', Consolas, monospace"
    fontWeight: 500
rounded:
  none: 0px
  chrome: 4px
  glass-sm: 16px
  glass-lg: 28px
spacing:
  1: 4px
  2: 8px
  3: 12px
  4: 16px
  6: 24px
  8: 32px
  12: 48px
  16: 64px
components:
  button-primary:
    background: "{colors.accent-lime}"
    color: "{colors.accent-lime-ink}"
    border: "3px solid {colors.ink-primary}"
    shadow: "6px 6px 0 rgba(0,0,0,0.55)"
    radius: "{rounded.chrome}"
  glass-panel:
    background: "{colors.glass-surface}"
    border: "1px solid {colors.glass-border}"
    radius: "{rounded.glass-lg}"
    backdropBlur: "20px"
---

## Overview

Le tennis pré-match est un exercice d'analyse froide (données, seuils, taille
d'échantillon) livré à des athlètes et coachs qui décident vite, sous pression.
L'interface doit porter les deux : la **rigueur brutaliste** d'un tableau de bord
(bords nets, contraste dur, rien de décoratif superflu) et la **clarté flottante**
d'un verre dépoli qui laisse le fond (un dégradé façon court dur/terre battue au
crépuscule) respirer derrière chaque bloc de contenu. Aucun élément n'emprunte à
la fois le vocabulaire du chrome (dur, anguleux, ombre portée à angle droit) et
celui du contenu (doux, flou, translucide) — la règle est stricte, jamais mélangée
à l'intérieur d'un même composant.

## Colors

- `bg-void` est le fond de page — jamais vu directement, toujours sous un
  dégradé de marque (voir Elevation).
- `accent-lime` est la SEULE couleur d'action primaire (bouton « Générer »,
  sélection active, focus ring) — jamais utilisée deux fois sur le même écran
  pour deux significations différentes.
- `accent-good` (Bloc 2, zones d'exploitation) et `accent-critical` (Bloc 3,
  risques) sont des couleurs de **statut réservées**, jamais recyclées comme
  couleur de série ; toujours accompagnées d'un libellé texte, jamais seules.
- La rampe séquentielle `seq-100 → seq-700` (bleu, un seul hue, luminosité
  monotone) encode l'intensité dans les heatmaps de service/retour — jamais un
  dégradé arc-en-ciel. En mode sombre (surface par défaut de ce site), l'ancre
  est inversée : `seq-700` (le plus sombre) représente une valeur proche de 0
  et se fond vers la surface ; `seq-100` (le plus clair) porte les valeurs
  hautes et « sort » de la surface sombre.

## Typography

- `display` (Archivo Black, 900, tracking négatif) : UNIQUEMENT les titres de
  niveau page et les nombres héros (stat tiles). Jamais plus de deux poids de
  police visibles sur un même écran.
- `body` (Inter) : tout le texte de rapport, les puces tactiques.
- `mono` (JetBrains Mono) : toute donnée chiffrée sourcée (n=, %, IC) — signale
  visuellement « ceci est une mesure », cohérent avec la convention du projet
  (`docs/MCP_NOTATION.md`) où chaque assertion est sourcée en échantillon.

## Layout

Grille à colonne unique centrée, largeur max 920px, empilement vertical strict
(sélecteur → stats rapides → Bloc 1 → Bloc 2 → Bloc 3). Pas de sidebar : le
rapport se lit comme un document, pas comme un dashboard multi-panneaux.
Espacement en échelle `spacing` (4/8/12/16/24/32/48/64px), jamais de valeur
arbitraire.

## Elevation & Depth

Deux registres, jamais mélangés :
- **Chrome brutaliste** (boutons, select, badges, cellules de heatmap) : ombre
  dure non floutée, décalée (`6px 6px 0 rgba(0,0,0,0.55)`), pas de blur.
- **Glass** (panneaux de contenu) : `backdrop-filter: blur(20px)` sur fond
  translucide + ombre diffuse large et douce (`0 24px 60px rgba(0,0,0,0.45)`),
  jamais d'ombre dure.
Le fond de page est un dégradé fixe (mesh radial vert profond → indigo → une
touche de terre battue), avec une grille brutaliste fine en surimpression à
très faible opacité — texture, jamais lisible comme élément d'UI.

## Shapes

- Chrome : coins nets (`{rounded.chrome}` = 4px, quasi carré).
- Glass : coins généreux (`{rounded.glass-lg}` = 28px sur les panneaux,
  `{rounded.glass-sm}` = 16px sur les sous-cartes).
C'est le seul mélange de rayons autorisé sur cette interface — et il est
systématique (jamais aléatoire) : sharp = structure/action, rond = contenu/verre.

## Components

- **Bouton primaire** : lime plein, bord noir 3px, ombre dure, texte display
  majuscule. Unique par écran.
- **Select** brutaliste : bord 2px, fond glass-surface-strong, pas de flèche
  custom fantaisiste (chevron simple, contraste AA).
- **Panneau glass** : voir tokens `components.glass-panel`.
- **Heatmap** : table HTML sémantique (`<th scope>`), cellule = rampe
  séquentielle, texte de cellule toujours en noir ou blanc selon la luminosité
  réelle de la cellule (contraste calculé, jamais supposé) — la table double
  comme vue accessible (valeurs visibles, pas seulement la couleur).
- **Barre ordinale** (position de contact off/déf) : un seul hue, quatre
  paliers de luminosité monotones — jamais quatre teintes catégorielles pour
  une variable qui a un ordre.
- **Badge de statut** (Bloc 2 / Bloc 3) : pastille couleur + icône + libellé
  texte — jamais la couleur seule.

## Do's and Don'ts

**Do**
- Garder `accent-lime` réservé à l'action/sélection primaire.
- Utiliser la rampe séquentielle validée (`dataviz`) pour toute heatmap ; ne
  jamais improviser une couleur de cellule.
- Toujours livrer la table de données brute à côté (ou à la place de) toute
  heatmap colorée — le contraste seul ne suffit jamais.
- Respecter WCAG AA (4.5:1 texte normal, 3:1 texte large / UI) sur tout texte
  posé sur une surface glass — recalculer si l'opacité du glass change.

**Don't**
- Ne jamais mélanger coins nets et coins arrondis à l'intérieur d'un même
  composant (seule l'alternance chrome/glass au niveau du composant est
  autorisée, jamais à l'intérieur).
- Ne jamais utiliser plus de deux poids de police par écran.
- Ne jamais utiliser `accent-good` / `accent-critical` comme couleur d'action
  ou de sélection — ce sont des couleurs de statut réservées.
- Ne jamais empiler plus de deux panneaux glass superposés (lisibilité du
  flou) — un panneau glass flotte sur le fond, pas sur un autre panneau glass.
