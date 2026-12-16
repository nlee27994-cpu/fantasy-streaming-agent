"""Delivers the report: a dated file, the GitHub Actions run summary, Discord."""

import json
import os
import urllib.request
from pathlib import Path


def save(markdown: str, today: str, folder: str = "reports") -> Path:
    path = Path(folder) / f"{today}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(markdown)
    return path


def send_discord(markdown: str, webhook: str) -> None:
    """Discord caps messages at 2000 characters, so send in chunks by line.
    Tables render poorly there, so only the text before the first table goes."""
    text = markdown.split("## Top free agents")[0].strip()
    chunks, cur = [], ""
    for line in text.splitlines(keepends=True):
        if len(cur) + len(line) > 1900:
            chunks.append(cur)
            cur = ""
        cur += line
    if cur:
        chunks.append(cur)
    for chunk in chunks:
        req = urllib.request.Request(
            webhook,
            data=json.dumps({"content": chunk}).encode(),
            headers={"Content-Type": "application/json", "User-Agent": "fantasy-agent"},
        )
        urllib.request.urlopen(req, timeout=15)
