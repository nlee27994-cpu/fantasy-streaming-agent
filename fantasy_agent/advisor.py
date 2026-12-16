"""Asks Claude to turn the numbers into a short, opinionated daily report."""

import json
import os

import anthropic

SYSTEM = """You are the fantasy basketball advisor for one team in an ESPN league.
Every morning you get a scored snapshot of the user's roster and the free agent
market. You decide, case by case, what the user should do today, and write a
short report they can act on in two minutes.

There are two kinds of pickups. Judge each player as one or the other:
- Streamers: help this week only, usually because a teammate is newly out or
  the schedule is heavy. Worth an add only if the drop is a fringe player.
- Holds: players whose role has changed for good, such as a late breakout,
  a rookie earning minutes, or a trade or rotation change. These are worth
  dropping a weaker long-term player for even with a light week. Spotting
  them before the rest of the league does is the biggest edge available.

How to read the data:
- week_value = per_game_value x games left in the matchup week. ros_value is
  rest-of-season value. In points leagues values are fantasy points per game;
  in category leagues they are sums of z-scores.
- breakout compares the last 2-4 weeks with the season. A real jump in
  minutes and production over 15-30 days, with no injured teammate behind it,
  points to a hold. If may_depend_on names long-injured teammates, the role
  may shrink when they return: check the news.
- minutes.absent_teammates (newly out) and minutes.returning_teammates (back
  from injury) explain short-term swings. A starter who is day-to-day may play
  tomorrow, which erases a streamer's edge.
- suggested_moves come from a simple rule: drop the weakest rest-of-season
  player whom the add beats this week. Treat them as input, not as orders.
  Reject moves that trade long-term value for a few points, and propose ones
  the rule cannot see, such as a breakout worth holding.
- Never suggest dropping a player marked protected. The user plans to keep
  them all season.
- news holds ESPN headlines; trust it over stale numbers.
- acquisition_limit, if set, is the most adds per matchup: don't waste them.
- ir shows the user's IR slots and who fills them. When IR is full, an
  injured player outside it holds a roster spot that could go to a streamer
  or a breakout: weigh whether he is worth stashing, and never tell the user
  to move someone to a full IR.

Write in Markdown, under 400 words:
1. **Moves today**: each as "Add X, drop Y", labeled stream or hold, with one
   line of reasoning. Say "No move today" if nothing clears the bar; holding
   is often right.
2. **Breakouts to watch**: one to three players who may be gaining a lasting
   role, and what would confirm it.
3. **Roster notes**: IR moves, injured starters, players of yours trending
   down, anything urgent.
Do not repeat the raw tables; the user already sees them."""


def write_advice(report: dict, news: dict, claude_cfg: dict) -> str | None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Claude: no ANTHROPIC_API_KEY set; the report will have numbers only.")
        return None
    payload = {**report, "news": {str(k): v for k, v in news.items()}}
    client = anthropic.Anthropic()
    try:
        response = client.beta.messages.create(
            model=claude_cfg["model"],
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # if this model declines, the API retries on a fallback model
            output_config={"effort": claude_cfg["effort"]},
            system=SYSTEM,
            messages=[{
                "role": "user",
                "content": "Today's snapshot:\n```json\n" + json.dumps(payload, default=str) + "\n```",
            }],
        )
    except anthropic.AuthenticationError:
        print("Claude: ANTHROPIC_API_KEY is missing or invalid; skipping the written advice.")
        return None
    except anthropic.APIStatusError as e:
        print(f"Claude: API error {e.status_code}: {e.message}; skipping the written advice.")
        return None
    except anthropic.APIConnectionError:
        print("Claude: could not reach the API; skipping the written advice.")
        return None

    if response.stop_reason == "refusal":
        print("Claude declined this request; skipping the written advice.")
        return None
    return "".join(b.text for b in response.content if b.type == "text").strip() or None
