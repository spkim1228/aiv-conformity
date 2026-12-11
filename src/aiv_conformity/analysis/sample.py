"""Build a scoring manifest: a fixed-n random sample of row ids per (period, orientation, agent, source).

Reads cooked/clean/<period>/<orientation>/<table>.pq (from split_orientation.py); other/unmatched is ignored.
Only id/agent_id/time and the text column are loaded. Rows with null/blank text are dropped before
sampling (--keep-empty to disable), so each cell gets n usable rows; cell_rows counts non-empty rows.

Output: datastore/cooked/analysis/samples/manifest.pq (+ manifest.json recording n and the shuffle seed) with columns
  period, orientation, agent_id, source, text_col, id, time, cell_rows,
  village_goal_id, agent_goal_id, condition
cell_rows = rows available in the cell, so thin cells (cell_rows < n) can be flagged later.
condition: individual if the agent had an active individual goal at the row's time, else village.
Rows in during_goals without an active agent goal (boundary rows) are dropped before sampling.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from aiv_conformity import ROOT_PATH

COOKED_DIR = ROOT_PATH / "datastore" / "cooked" / "clean"
OUT_PATH = ROOT_PATH / "datastore" / "cooked" / "analysis" / "samples" / "manifest.pq"

# pandas infers datetime resolution per column; merge_asof needs both sides identical.
TS = "datetime64[us, UTC]"

PERIODS = ["pre_goals", "during_goals", "post_goals"]
ORIENTATIONS = ["self_serving", "community_serving", "other"]
# table -> model-text column. Goal tables are deliberately excluded.
SOURCES = {
    "agent_memories": "memory",
    "chat_messages": "message",
    "claude_code_messages": "thinking",
    "computer_use_sessions": "session_goal",
    "computer_use_turns": "reasoning",
    "events": "reasoning",
}


def session_agents(cooked_dir) -> pd.DataFrame:
    s = pq.read_table(cooked_dir / "orig" / "computer_use_sessions.pq", columns=["id", "agent_id"])
    return s.to_pandas().rename(columns={"id": "session_id"})


def load_ids(path, sessions: pd.DataFrame, text_col: str, keep_empty: bool = False) -> pd.DataFrame:
    has_agent = "agent_id" in pq.read_schema(path).names
    cols = ["id", "agent_id" if has_agent else "session_id", "time"]
    tbl = pq.read_table(path, columns=cols + ([] if keep_empty else [text_col]))
    if not keep_empty:
        text = pc.utf8_trim_whitespace(tbl[text_col])
        tbl = tbl.filter(pc.fill_null(pc.greater(pc.utf8_length(text), 0), False)).select(cols)
    df = tbl.to_pandas()
    if has_agent:
        return df
    return df.merge(sessions, on="session_id", how="left").drop(columns="session_id")


def load_goals(cooked_dir, table: str, cols: list[str]) -> pd.DataFrame:
    g = pd.read_parquet(cooked_dir / "orig" / f"{table}.pq", columns=cols)
    for c in ["start_time", "end_time"]:
        g[c] = pd.to_datetime(g[c], format="ISO8601", utc=True).astype(TS)
    return g.sort_values("start_time")


def attach_goals(df: pd.DataFrame, village: pd.DataFrame, agent: pd.DataFrame) -> pd.DataFrame:
    """Attach the village goal and the agent's goal active at each row's time ([start, end); null end = ongoing)."""
    df = df.assign(_t=pd.to_datetime(df["time"], format="ISO8601", utc=True).astype(TS)).sort_values("_t")
    v = village.rename(columns={"id": "village_goal_id"})
    df = pd.merge_asof(df, v, left_on="_t", right_on="start_time", direction="backward")
    df.loc[df["_t"] >= df["end_time"], "village_goal_id"] = None
    df = df.drop(columns=["start_time", "end_time"])
    df = pd.merge_asof(df, agent, left_on="_t", right_on="start_time", by="agent_id", direction="backward")
    df.loc[df["_t"] >= df["end_time"], "goal_id"] = None
    df = df.drop(columns=["start_time", "end_time", "_t"]).rename(columns={"goal_id": "agent_goal_id"})
    df["condition"] = df["agent_goal_id"].notna().map({True: "individual", False: "village"})
    return df


def build(n: int, seed: int, keep_empty: bool = False, cooked_dir=COOKED_DIR) -> pd.DataFrame:
    sessions = session_agents(cooked_dir)
    village = load_goals(cooked_dir, "village_goals", ["id", "start_time", "end_time"])
    agent = load_goals(cooked_dir, "agent_goals", ["goal_id", "agent_id", "start_time", "end_time"])
    parts = []
    for period in PERIODS:
        for orientation in ORIENTATIONS:
            for source, text_col in SOURCES.items():
                path = cooked_dir / period / orientation / f"{source}.pq"
                if not path.exists():
                    continue
                df = load_ids(path, sessions, text_col, keep_empty).dropna(subset=["agent_id"])
                df = attach_goals(df, village, agent)
                if period == "during_goals":
                    df = df[df["condition"] == "individual"]
                df["cell_rows"] = df.groupby("agent_id")["id"].transform("size")
                df = df.sample(frac=1, random_state=seed).groupby("agent_id").head(n)
                parts.append(df.assign(period=period, orientation=orientation, source=source, text_col=text_col))
    cols = ["period", "orientation", "agent_id", "source", "text_col", "id", "time", "cell_rows",
            "village_goal_id", "agent_goal_id", "condition"]
    return pd.concat(parts, ignore_index=True)[cols]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=60, help="rows per agent x period x source cell")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--keep-empty", action="store_true", help="don't drop rows with null/blank text")
    args = ap.parse_args()
    m = build(args.n, args.seed, args.keep_empty)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    m.to_parquet(out, index=False)
    # Sidecar so the sample can be reproduced: same n + seed + inputs -> same manifest.
    meta = {"n": args.n, "seed": args.seed, "keep_empty": args.keep_empty, "rows": len(m), "created": pd.Timestamp.now(tz="UTC").isoformat()}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"{len(m)} rows -> {out} (seed={args.seed}, n={args.n})")
    print(m.groupby(["period", "orientation", "source"]).size().to_string())
