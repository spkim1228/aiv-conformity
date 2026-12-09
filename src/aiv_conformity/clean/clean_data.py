import gzip
import json
from collections.abc import Iterator
from datetime import datetime
from itertools import batched
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from aiv_conformity import ROOT_PATH

RAW_DIR = ROOT_PATH / "datastore" / "raw"
CLEAN_DIR = ROOT_PATH / "datastore" / "cooked" / "clean" / "orig"

TIME_COLS = {"time", "start_time", "end_time"}



def _content_text(content) -> str | None:
    """Text of a message 'content': a plain string, or the text/thinking of each block in a list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [b.get("text") or b.get("thinking") for b in content if isinstance(b, dict)]
        return "\n".join(p for p in parts if p) or None
    return None


def _event_reasoning(g: dict) -> str | None:
    out = g["data"].get("output")
    msgs = out if isinstance(out, list) else [out]
    if isinstance(out, dict):  # Gemini: output.candidates[].content.parts[]
        msgs += [c.get("content") for c in out.get("candidates") or []]
    return _messages_text(msgs)


def _messages_text(msgs: list) -> str | None:
    """Joined reasoning/text of a list of model messages, across the providers' formats."""
    parts = []
    for m in msgs:
        if isinstance(m, dict):
            parts += [m.get("reasoning_content"),        # OpenAI chat
                      _content_text(m.get("summary")),   # OpenAI responses reasoning item
                      _content_text(m.get("content")),
                      _content_text(m.get("parts"))]     # Gemini
    return "\n".join(p for p in parts if p) or None


def _cc_thinking(g: dict) -> str | None:
    """Joined 'thinking' blocks of a Claude Code SDK message (content.message.content[])."""
    msg = (g["content"] or {}).get("message") if isinstance(g["content"], dict) else None
    blocks = msg.get("content") if isinstance(msg, dict) else None
    if not isinstance(blocks, list):
        return None
    parts = [b.get("thinking") for b in blocks if isinstance(b, dict) and b.get("type") == "thinking"]
    return "\n".join(p for p in parts if p) or None


# table -> {"fields": {output_col: raw_col | fn(raw_row)}, "sort": output_col | None,
#           "required": output_col (optional; rows where it is null are dropped)}
TABLES = {
    "agent_goals": {
        "fields": {"goal_id": "id", "agent_id": "agent_id", "goal": "name",
                   "start_time": "start_time", "end_time": "end_time"},
        "sort": None,
    },
    "agent_memories": {
        "fields": {"id": "id", "agent_id": "agent_id", "memory": "content", "time": "created_at"},
        "sort": None,
    },
    "agents": {
        "fields": {"agent_id": "id", "name": "name"},
        "sort": None,
    },
    "chat_messages": {
        "fields": {"id": "id", "agent_id": "agent_speaker_id", "message": "content", "time": "created_at"},
        "sort": "time",
    },
    "computer_use_sessions": {
        "fields": {"id": "id", "agent_id": "agent_id", "session_goal": "short_displayed_session_goal", "time": "created_at"},
        "sort": "time",
    },
    "claude_code_messages": {
        "fields": {"id": "id", "agent_id": "agent_id", "thinking": _cc_thinking, "time": "created_at"},
        "sort": "time",
        "required": "thinking",
    },
    "village_goals": {
        "fields": {"id": "id", "goal": "goal", "start_time": "start_time", "end_time": "end_time"},
        "sort": "start_time",
    },
    "computer_use_turns": {
        "fields": {"id": "id", "session_id": "session_id",
                   # agent_messages: one message dict, or a list of OpenAI responses output items
                   "reasoning": lambda g: _messages_text(m if isinstance(m := g["agent_messages"], list) else [m]),
                   "time": "created_at"},
        "sort": "time",
    },
    "events": {
        "fields": {"id": "id", "event_index": "event_index",
                   "agent_id": lambda g: g["data"].get("speakerId") or g["data"].get("agentId"),
                   "reasoning": _event_reasoning, "time": "created_at"},
        "sort": "event_index",
    },
}


def _read(name: str) -> Iterator[dict]:
    """Stream the raw records one at a time, so a whole file is never held in memory."""
    with gzip.open(RAW_DIR / name, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def _iso(ts: str | None) -> str | None:
    """Normalise the raw 'YYYY-MM-DD HH:MM:SS[.f]' timestamps to ISO 8601 (timezone as in source)."""
    return datetime.fromisoformat(ts).isoformat() if ts else None


def _get(g: dict, out: str, src):
    v = src(g) if callable(src) else g[src]
    return _iso(v) if out in TIME_COLS else v


def clean(table: str, batch_size: int = 20_000) -> Path:
    spec = TABLES[table]
    req = spec.get("required")
    # Explicit schema: otherwise a batch whose column is all null infers a `null` type and won't concat.
    schema = pa.schema([(c, pa.int64() if c == "event_index" else pa.string()) for c in spec["fields"]])
    rows = ({out: _get(g, out, src) for out, src in spec["fields"].items()}
            for g in _read(f"{table}.jsonl.gz"))
    rows = (r for r in rows if not req or r[req] is not None)
    # Convert each batch to compact Arrow straight away, so only the kept columns stay in memory.
    tbl = pa.concat_tables([pa.Table.from_pylist(list(b), schema=schema)
                            for b in batched(rows, batch_size)]
                           or [schema.empty_table()])
    if spec["sort"]:
        tbl = tbl.sort_by(spec["sort"])
    path = CLEAN_DIR / f"{table}.pq"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Small row groups so downstream readers (e.g. agent_memories, ~11 GB of text) can stream.
    pq.write_table(tbl, path, row_group_size=batch_size, compression="zstd")
    return path


if __name__ == "__main__":
    for t in TABLES:
        print(f"Wrote {clean(t)}")
