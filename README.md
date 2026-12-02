# Ten

**Pre-match tactical scouting for pro tennis, built on decision quality, not raw stats.**

Ten reads 1.28 million charted ATP points and produces a 3-block scouting report for any matchup:
how the opponent decides, where you can exploit him, and where he will hurt you.
Every claim in the report is quantified, sourced with its sample size, and tested for statistical significance.

```text
$ python scripts/matchup_cli.py        # report excerpt, translated from French
> Player to prepare : Rafael Nadal
> Opponent          : Jannik Sinner

Block 2 · Exploitation zones
- When Sinner serves to the BODY on deuce / 2nd serve (52%, n=803),
  Nadal wins the return point 57% of the time
  (net edge +4.0 pts vs an average returner, n=529).

Block 3 · Risks to manage
- When Nadal serves to the BODY on ad / 2nd serve (43%, n=695),
  Sinner punishes it 58% of the time (net edge +3.2 pts, n=544).
```

Full sample report: [Nadal vs Sinner](matchup/Rafael_Nadal_vs_Jannik_Sinner/report.md) · [all 90 matchups](matchup/)

---

## Why

Coaches prepare matches with intuition and descriptive stats. Stats say **what** happened.
They do not say **why**, or **in which situation**.

Ten models each player's **situational decisions** (court zone, score, pressure) and splits
every shot into two parts:

| Component | Question it answers |
|---|---|
| **Shot_IQ** | Was it the right shot to choose? (decision) |
| **VACC** | Was it executed well? (execution) |

A player who loses big points because of bad choices needs a different plan than a player who chooses well and misses.

## Results

| | |
|---|---|
| Data | 1,284,276 men's points, shot by shot (Match Charting Project) |
| Value model | Out-of-sample **AUC 0.635** vs 0.534 for a score-only baseline |
| Reports | **90 matchups** generated (10 players, every ordered pair) |
| Reliability | Bootstrap confidence intervals and Bayesian shrinkage on every edge |
| Tests | **230 tests** (pytest) |

## How it works

```text
Match Charting Project (raw shot sequences)
        │
        ▼
Parse + encode          score, serve side, 17 court zones, offensive/defensive band
        │
        ▼
Value model V(s)        hierarchical Markov chain: point → game → set → match
        │
        ▼
Shot quality            SQ = Shot_IQ (decision) + VACC (execution), point importance I(s)
        │
        ▼
Player model            serve tendencies, return strength, rally patterns, behaviour under pressure
        │
        ▼
Matchup engine          X vs Y, edge vs population, bootstrap CI, shrinkage
        │
        ▼
3-block report          opponent profile · exploitation zones · risks
```

**V2** adds an "ideal player" reference π\*: each player is first diagnosed against the ideal,
then the gap is crossed with the opponent's specific strengths.

## Built on research

- Newton & Aslam (2006), *Monte Carlo Tennis*: hierarchical Markov win probability
- Klaassen & Magnus (2001), *Are Points in Tennis iid?*: point importance and pressure
- Chan, Fearing, Fernandes & Kovalchik (2021): decision vs execution split
- Kovalchik & Reid (2018): shot taxonomy from tracking data

Details: [`docs/SCIENCE.md`](docs/SCIENCE.md) · design decisions: [`docs/ADR.md`](docs/ADR.md) ·
statistical rigour: [`docs/EDGE_RELIABILITY.md`](docs/EDGE_RELIABILITY.md)

## Quick start

```bash
git clone https://github.com/taodous/ten.git && cd ten
pip install -r requirements.txt

# Data: Match Charting Project
git clone --depth 1 https://github.com/JeffSackmann/tennis_MatchChartingProject data/raw/mcp

# Interactive matchup report
python scripts/matchup_cli.py            # sample of 2,500 matches (fast)
python scripts/matchup_cli.py --full     # full dataset

# Tests
pytest
```

## Stack

Python · pandas · NumPy · scikit-learn · XGBoost · matplotlib / seaborn · pytest · Jupyter

## Status

- **V1** (decision model, matchup engine, statistical rigour): complete and frozen
- **V2** (ideal player reference, two-step matchup): MVP complete, end-to-end demo in [`notebooks/06_matchup_v2.ipynb`](notebooks/06_matchup_v2.ipynb)
- Next: tracking data (contact position, speed) to replace the proxies derived from charting data

---

Data: [Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject) by Jeff Sackmann, licence CC BY-NC-SA 4.0. Non-commercial research use.
