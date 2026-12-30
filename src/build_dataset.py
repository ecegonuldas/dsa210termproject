"""Build a local numeric table from the active branches of a ChatGPT export."""
import csv
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
DAY = 86400


def extract(chat):
    nodes = chat.get("mapping") or {}
    key = chat.get("current_node")
    visited = set()
    turns = []
    while key:
        if key in visited or key not in nodes:
            return "invalid_path"
        visited.add(key)
        node = nodes[key]
        msg = node.get("message") or {}
        if (msg.get("author") or {}).get("role") == "user":
            meta = msg.get("metadata") or {}
            if not meta.get("is_visually_hidden_from_conversation"):
                turns.append(msg)
        key = node.get("parent")
    if not turns:
        return "no_user"
    turns.reverse()
    times = [m.get("create_time") for m in turns]
    if any(type(t) not in (int, float) or not math.isfinite(t) for t in times):
        return "invalid_time"
    if times != sorted(times):
        return "unordered_time"
    content = turns[0].get("content") or {}
    parts = content.get("parts") or []
    text = " ".join(p for p in parts if isinstance(p, str)).strip()
    start = times[0]
    local = datetime.fromtimestamp(start, ZoneInfo("Europe/Istanbul"))
    count = sum(t <= start + DAY for t in times[1:])
    row = dict(start_epoch=start, hour=local.hour, weekday=local.weekday(),
               word_count=len(text.split()), char_count=len(text),
               question_count=text.count("?"), follow_up_count_24h=count,
               target=int(count >= 2))
    return times[-1], row


def main():
    stats = Counter()
    rows, seen = [], set()
    cutoff = 0
    files = sorted((ROOT / "data/raw").glob("conversations-*.json"))
    if not files:
        raise SystemExit("No conversation files in data/raw")
    for path in files:
        with path.open(encoding="utf-8") as stream:
            chats = json.load(stream)
        for chat in chats:
            stats["total"] += 1
            cid = chat.get("conversation_id") or chat.get("id")
            if not cid or cid in seen:
                stats["missing_or_duplicate_id"] += 1
                continue
            seen.add(cid)
            result = extract(chat)
            if isinstance(result, str):
                stats[result] += 1
                continue
            last, row = result
            cutoff = max(cutoff, last)
            if row["char_count"]:
                rows.append(row)
            else:
                stats["no_opening_text"] += 1
    # Last observed user event is a conservative proxy for export time.
    eligible = sorted((r for r in rows if r["start_epoch"] + DAY <= cutoff),
                      key=lambda r: r["start_epoch"])
    stats["incomplete_window"] = len(rows) - len(eligible)
    stats["eligible"] = len(eligible)
    for label in (0, 1):
        stats[f"target_{label}"] = sum(r["target"] == label for r in eligible)
    for key, value in stats.items():
        print(f"{key}: {value}")
    if not eligible:
        raise SystemExit("No eligible rows. No file written.")
    output = ROOT / "data/processed/features.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(eligible[0]))
        writer.writeheader()
        writer.writerows(eligible)


if __name__ == "__main__":
    main()
