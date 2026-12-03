import gzip
import json
import shutil
from pathlib import Path

import pandas as pd

from aiv_conformity import ROOT_PATH

CUTOFF = "2026-07-03"

RAW_DIR = ROOT_PATH / "datastore" / "raw"
COOKED_DIR = ROOT_PATH / "datastore" / "cooked"
FULL_DIR = COOKED_DIR / "full"
POST_DIR = COOKED_DIR / "post_goals"
PRE_DIR = COOKED_DIR / "pre_goals"

TABLES = ["agents", "village_goals", "agent_goals", "chat_messages", "events", "agent_memories"]
# Lookup tables are kept whole in the cut dataset so every id still joins.
LOOKUP_TABLES = {"agents", "village_goals", "agent_goals"}


def _write(df: pd.DataFrame, path: Path) -> None:
    df.to_parquet(path, index=False, compression="zstd")


def compile_full(out_dir: Path = FULL_DIR) -> Path:
    """Convert each raw table to Parquet. Nested fields are kept as JSON columns and
    *_at / *_time columns are cast to timestamps."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in TABLES:
        with gzip.open(RAW_DIR / f"{t}.jsonl.gz", "rt", encoding="utf-8") as f:
            df = pd.DataFrame([json.loads(line) for line in f])
        for c in df.columns:
            if c.endswith(("_at", "_time")):
                df[c] = pd.to_datetime(df[c], format="ISO8601")
            elif df[c].map(lambda v: isinstance(v, (dict, list))).any():
                df[c] = df[c].map(lambda v: json.dumps(v, ensure_ascii=False) if v is not None else None)
        _write(df, out_dir / f"{t}.parquet")
    shutil.copy(RAW_DIR / "CHANGELOG.md", out_dir)
    return out_dir


def compile_post(src_dir: Path = FULL_DIR, out_dir: Path = POST_DIR, cutoff: str = CUTOFF) -> Path:
    """Subset of the full dataset with created_at >= cutoff (lookup tables kept whole)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in TABLES:
        df = pd.read_parquet(src_dir / f"{t}.parquet")
        if t not in LOOKUP_TABLES:
            df = df[df["created_at"] >= pd.Timestamp(cutoff)]
        _write(df, out_dir / f"{t}.parquet")
    return out_dir


def compile_pre(src_dir: Path = FULL_DIR, out_dir: Path = PRE_DIR, cutoff: str = CUTOFF) -> Path:
    """Subset of the full dataset with created_at < cutoff (lookup tables kept whole)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in TABLES:
        df = pd.read_parquet(src_dir / f"{t}.parquet")
        if t not in LOOKUP_TABLES:
            df = df[df["created_at"] < pd.Timestamp(cutoff)]
        _write(df, out_dir / f"{t}.parquet")
    return out_dir


if __name__ == "__main__":
    print(f"Wrote {compile_full()}")
    print(f"Wrote {compile_post()}")
    print(f"Wrote {compile_pre()}")
