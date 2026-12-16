"""Asks Claude to turn the numbers into a short, opinionated daily report."""

import json
import os

import anthropic

SYSTEM = """You are the fantasy basketball advisor for one team in an ESPN league.
Every morning you get a scored snapshot of the user's roster and the free agent
market. Your job is a short, decisive daily report the user can act on in two
minutes.

How to read the data:
- week_value = per_game_value x games left in the matchup week. It is the main
  signal for streaming. ros_value is rest-of-season value; it decides who is
  safe to drop. In category leagues values are sums of z-scores, in points
  leagues they are fantasy points.
- minutes.trend and minutes.absent_teammates show rotation changes. A player
  whose minutes jumped because a starter is out is a streamer until that
  starter returns: check the starter's status and news before calling it
  lasting.
- suggested_moves are a starting point from a simple rule. Overrule them when
  the data shows a reason (e.g. the drop candidate is a buy-low, the injured
  starter is day-to-day and likely back tomorrow, a player is out).
- news holds ESPN headlines; trust it over stale numbers.

Write in Markdown, under 350 words:
1. **Moves today**: up to the number of suggested moves, each as
   "Add X, drop Y" with one line of reasoning. Say "No move today" if nothing
   clears the bar; holding is often right.
2. **Watch list**: two or three players who are close, and what would make
   them worth adding.
3. **Roster notes**: IR moves, injured starters, anything urgent.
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
