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
5. **Delivers it** to the GitHub Actions run page, and to Discord if you set a
   webhook.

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

## Backtest: checking the model against 5 past seasons

`python -m backtest.run` (needs `pip install -r backtest/requirements.txt`)
downloads ESPN box scores for 2021-22 through 2025-26 (about 3.5 MB), then
predicts each player's fantasy points in every game from what was known
before tip-off, including which teammates were out. Models are tuned on the
first four seasons and scored once on 2025-26.

Claude is deliberately not one of the models: it has read about those
seasons, so testing it on them wouldn't be fair. Its judgment can only be
judged on games after its training data ends.
