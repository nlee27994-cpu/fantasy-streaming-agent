# Fantasy streaming agent (ESPN basketball)

Every morning this looks at your ESPN league's free agents and your roster,
then tells you who to stream and who to drop. It pays special attention to
**minutes opening up because players ahead in the rotation are hurt**.

## What it does each day

1. **Pulls from ESPN**: your league's scoring settings, every roster, the top
   150 free agents (by % rostered), injury statuses, stats from the last 7, 15
   and 30 days plus the season, and the NBA schedule.
2. **Scores every free agent for this week**:
   - blends recent stats, weighting the last 7 days most
   - finds rotation players (15+ MPG) who are out or day-to-day on each NBA
     team, estimates the minutes a free agent picks up (more when positions
     overlap), and subtracts any jump his last-7 minutes already show, so the
     same opportunity isn't counted twice
   - scales his counting stats to those minutes, then values him in your
     league's format: fantasy points, or category z-scores against rostered
     players (percentages weighted by attempts, turnovers counted negative,
     punted categories ignored)
   - multiplies by the games his team has left in your matchup week
3. **Finds drop candidates**: your weakest players by rest-of-season value,
   minus anyone you protect or have in an IR slot. It suggests a move when a
   free agent beats one of them for this week.
4. **Asks Claude** to check the numbers against the latest ESPN headlines and
   write a short report: moves today, a watch list and roster notes. Claude
   can overrule the simple rule, for example when an injured starter is about
   to return.
5. **Delivers it** to the GitHub Actions run page, to Discord if you set a
   webhook, and to the website: https://nlee27994-cpu.github.io/fantasy-streaming-agent/
   (latest report, plus every earlier day under "All days"). Sections: suggested
   moves, best free agents, this week's matchup, breakout tracker (breakouts,
   still rising, rookies), **declining players**, drop candidates and your roster.
   Click a column heading to sort.

## Setup (about 10 minutes)

1. **Fill in `config.yaml`**: `league_id` and `team_id` (both are in the URL of
   your ESPN team page) and `year` (2027 for the 2026-27 season). Add any
   players you never want dropped to `protected`.
2. **Get your ESPN cookies** (needed for private leagues). Log in to
   fantasy.espn.com on a computer, open the browser's developer tools, go to
   Application (Chrome) or Storage (Firefox), then Cookies, and copy the
   values of `espn_s2` and `SWID` (keep the curly braces in SWID).
3. **Get a Claude API key** at console.anthropic.com. This is optional: without
   one you still get the numbers, just not the written advice. One report a
   day costs a few cents.
4. **Push this folder to a GitHub repository** (a private one is fine), then
   go to Settings, Secrets and variables, Actions, and add the repository
   secrets `ESPN_S2`, `ESPN_SWID` and `ANTHROPIC_API_KEY`. Add
   `DISCORD_WEBHOOK_URL` too if you want reports in Discord (Discord channel
   settings, Integrations, Webhooks).
5. **Test it**: on the Actions tab, open "Daily streaming report" and click
   "Run workflow". The report shows on the run's summary page. After that it
   runs by itself every morning.

## Running it on your own computer

```bash
pip install -r requirements.txt
export ESPN_S2='...' ESPN_SWID='{...}' ANTHROPIC_API_KEY='...'
python run.py                  # full report
python run.py --no-claude      # numbers only
python run.py --save-snapshot today.json   # keep the raw data
python run.py --snapshot today.json        # re-run on it without calling ESPN
python -m pytest -q            # tests
```

## Tuning

Everything is in `config.yaml`: how much recent games count (`blend`), how
many minutes a backup absorbs when a starter is out (`opportunity`), how many
moves a day to suggest, and how big a gain a move needs.

## Known limits

- Injury statuses come from ESPN and can lag official NBA reports by a few
  hours. The morning run usually sees the overnight news.
- It values players in isolation and doesn't yet look at your current
  matchup, such as which categories are close or already won.
- It doesn't track your weekly acquisition limit. The limit is passed to
  Claude, but your remaining adds aren't.

## Privacy in a public repository

Your ESPN cookies and API key are GitHub secrets: they are never in the code,
and GitHub hides them in run logs. The daily reports, however, appear on each
run's summary page, and anyone can open the Actions tab of a public repository.
They show your roster and the moves suggested. To keep them to yourself, make
the repository private (Settings, General, Danger Zone, Change visibility);
scheduled runs still work there.

The website is public too: it shows your roster, the suggested moves and the
other teams' names in the "Owner" column. GitHub Pages from a private
repository needs a paid GitHub plan; on the free plan, making the repository
private takes the website down.

## Backtest: checking the model against 5 past seasons

`python -m backtest.run` (needs `pip install -r backtest/requirements.txt`)
downloads ESPN box scores for 2021-22 through 2025-26 (about 3.5 MB), then
predicts each player's fantasy points in every game from what was known
before tip-off, including which teammates were out. Models are tuned on the
first four seasons and scored once on 2025-26.

Claude is deliberately not one of the models: it has read about those
seasons, so testing it on them wouldn't be fair. Its judgment can only be
judged on games after its training data ends.

### Decision scenarios (`python -m backtest.scenarios`)

Walk-forward over 2022-23 .. 2025-26 (each season trained only on earlier ones).
S1 = 591 daily streamer picks from players outside the top 156; S2 = 1,870 picks of
a teammate when a 25+ MPG player is newly out. Score = the pick's actual points
over the next 7 days.

| Model | S1 pick pts | vs agent rule (95% CI) | S2 pick pts | vs agent rule (95% CI) |
|---|---|---|---|---|
| Neural net | 90.0 | +2.6 [-0.7, +5.9] | 85.6 | +2.3 [+1.1, +3.3] |
| Ensemble (trees + net + DFS) | 89.2 | +1.8 [-1.2, +4.7] | 85.7 | +2.4 [+1.3, +3.5] |
| Boosted trees | 89.1 | +1.7 [-1.5, +5.1] | 85.3 | +1.9 [+0.8, +3.0] |
| Usage redistribution (DFS) | 89.0 | +1.6 [-1.4, +4.8] | 85.1 | +1.7 [+0.7, +2.9] |
| WOWY | 88.8 | +1.4 [-1.1, +3.9] | 84.9 | +1.5 [+0.6, +2.5] |
| EWMA | 88.2 | +0.7 | 84.6 | +1.2 |
| Marcel | 88.0 | +0.6 | 84.9 | +1.6 |
| Agent rule (live) | 87.4 | 0 | 83.4 | 0 |
| Season average | 79.0 | -8.5 | 83.8 | +0.5 |

### Live agent uses the ensemble

The daily report's per-game numbers now come from the ensemble (boosted trees +
neural net + usage redistribution), retrained each run on the five finished
seasons and fed this season's box scores through last night, with ESPN's OUT
players marked absent (`fantasy_agent/projection.py`, `ensemble: true` in
config.yaml). Players with fewer than 5 games, non-default scoring, or any
failure fall back to the older rule; the report's second line says which was used.

### Minutes x points per minute, learning as the season goes

The live projection is now two models: **minutes** he'll play and **fantasy
points per minute** when he plays; points = minutes x rate. Both retrain every
run on five past seasons plus this season's games so far (counted x3).
`python -m backtest.continuous` checks this by retraining every 14 days through
2023-24 .. 2025-26:

| Model | Minutes MAE | FP/min MAE | Points MAE | Streamer picks vs old ensemble | Injury fill-ins vs old ensemble |
|---|---|---|---|---|---|
| Minutes x rate, in-season x3 (live) | 4.80 | 0.338 | 9.09 | +0.8 [-2.0, +3.5] | -0.3 [-1.2, +0.6] |
| Minutes x rate, static | 4.82 | 0.338 | 9.10 | +0.0 | -0.9 |
| Old ensemble, static | | | 9.15 | 0 | 0 |
| Last-7 average | 5.65 | 0.346 | 9.90 | -0.9 | -2.4 |

Minutes are where the edge is; a player's points per minute is stable and
hard to beat. Every run logs its predictions to `history/predictions.csv` and
grades past ones in `history/scorecard.md` (by week, next to a naive guess), so
you can watch whether it keeps improving. Both files are public, like the repo;
they list NBA players' projections, not your roster.

### How much should points per minute favor recent games? (`python -m backtest.rate_weights`)

85 ways of estimating a player's FP/min from his earlier games, scored on the
next game (minutes-weighted), chosen on 2021-25 and checked on 2025-26:

| Setting | 2021-25 error | 2025-26 error |
|---|---|---|
| Half-life 20 games, shrunk to last season's rate by 100 min (chosen) | 0.3337 | 0.3434 |
| Season to date, no recency | 0.3384 | 0.3488 |
| Half-life 5 games | 0.3428 | 0.3547 |
| Half-life 2 games | 0.3573 | 0.3699 |

FP/min is mostly skill: heavy recency chases noise. Mild recency plus last
season's rate as a starting point is best. That estimate is now an input to the
FP/min model (`fpm_rate`, `last_rate`); in the full model it trims FP/min error
slightly (0.3426 -> 0.3414) with points error unchanged, because the trees were
already weighting recent games. Recency matters for minutes, not much for rate.

### Breakout tracker (`python -m backtest.breakouts`)

Every player, rostered or not, all rookies included. Every 14 days of
2022-23 .. 2025-26, each variant uses only earlier games to project the next
60 days, and is scored on its top 15 (walk-forward; learned variants train on
earlier seasons only):

| Variant | Breakout vs last season: top-15 real % | Still rising: top-15 gain vs hot hand | Error, players whose level moved |
|---|---|---|---|
| Retention-weighted minutes x FP/min (live) | 68% | +0.95 [+0.35, +1.66] | **4.49** |
| Recent minutes x steadied FP/min | **69%** | **+1.20 [+0.57, +1.90]** | 4.68 |
| Learned (boosted trees), all signals | 63% | +1.13 [-0.01, +2.31] | 4.58 |
| Injury-aware (discount minutes seen only while teammates sit) | 66% | -0.53 | 4.71 |
| Hot hand (last 10 games) | 67% | 0 | 5.41 |
| Season average | 63% | -2.99 | 4.68 |

What sticks, over the next 60 days, of a minutes jump:
- rookies / 2nd-year players keep about 85-90%; veterans about 70-78%
- injury-fueled veteran gains keep ~70%; when the injured teammates actually
  came back (494 cases) players kept a median 62% of the gain, 73% if their
  FP/min had also risen, 56% if it hadn't
- passing someone in the rotation and "healthy-game minutes" were too noisy to
  help; FP/min rising and youth are the signals that minutes will stick

After a trade only games with his new team count as "recent" (a new team is a
new role, not a slump), which improved both minutes-based variants above.

Named breakouts (Jalen Johnson 2023-24, Nickeil Alexander-Walker 2025-26, Dyson
Daniels, Ryan Rollins, Reed Sheppard, Christian Braun, Coby White, Ajay
Mitchell, ...) are flagged at the first checkpoint (4 weeks in) by every
variant. The variants differ on false alarms: late-season tank minutes (Dalano
Banton 2023-24, Gui Santos 2025-26) fool the hot hand in Feb/Mar; the learned
variants mostly don't.

### Declining players (`python -m backtest.declines`)

The breakout checkpoints turned around: who will score LESS over the next 60
days? Two questions, scored walk-forward on 2023-24 .. 2025-26, ranking the
players who matter (20+ FP/G) by projected change and grading the 15 lowest at
each checkpoint:

| Variant | Decline vs last season: real % (6+ FP/G down) | actual change | Falling from season avg: real % (5+ down) | actual change |
|---|---|---|---|---|
| **Retention minutes x FP/min, 20% reverted to prior** (live) | 70.9 | -9.30 | **41.5** | **-4.13** |
| Retention-weighted minutes x FP/min | 71.4 | **-9.35** | 37.8 | -3.61 |
| Blend: retention + learned | **72.4** | -9.20 | 36.5 | -3.33 |
| Recent minutes x FP/min reverted to prior | 67.7 | -9.03 | 39.8 | -3.80 |
| Learned (gradient boosting), all signals | 68.4 | -8.65 | 35.3 | -2.87 |
| Drop classifier (learns P(real drop) directly) | 61.7 | -7.88 | 30.1 | -2.36 |
| Cold hand (last 10 games) | 65.2 | -8.73 | 25.9 | -2.04 |
| Season average | 68.9 | -9.12 | 20.5 | -1.01 |

The live pick finds falls 2.1 FP/G bigger than the cold hand [95% CI +1.5,
+2.8] and is within noise of the best on decline vs last season. The pull-back
share (20%) is fit on earlier seasons only. What preceded a fall (base rate
19%): FP/min running 0.10+ above his prior (30% fell), season average 5+ over
last season (30%), minutes down 3+ (26%), moved to the bench (26%). Cold
shooters fell less often than average (13%): they tend to bounce back.

The report shows two lists: down vs last season (among players still at 18+
FP/G, so the ones who already collapsed don't fill it) and falling from here
(vs this season's average), plus your own players trending down.
