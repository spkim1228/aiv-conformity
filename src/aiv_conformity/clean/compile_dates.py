"""Split each cleaned table by time into pre_goals / during_goals / post_goals.

cooked/clean/orig/<table>.pq -> cooked/clean/<period>/<table>.pq. Tables without a `time` column are skipped.
Streams one record batch at a time with Arrow, so memory stays flat even for agent_memories.
"""

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from aiv_conformity import ROOT_PATH

GOALS_START = pd.Timestamp("2026-07-06", tz="UTC")
GOALS_END = pd.Timestamp("2026-11-10", tz="UTC")

COOKED_DIR = ROOT_PATH / "datastore" / "cooked"
CLEAN_DIR = COOKED_DIR / "clean"
ORIG_DIR = CLEAN_DIR / "orig"
PERIODS = ["pre_goals", "during_goals", "post_goals"]


def masks(batch: pa.RecordBatch) -> dict[str, pa.Array]:
    # Times are ISO strings with mixed precision/offsets; pandas parses them robustly per batch.
    t = pd.to_datetime(batch["time"].to_pandas(), format="ISO8601", utc=True)
    m = {
        "pre_goals": t < GOALS_START,
        "during_goals": (t >= GOALS_START) & (t < GOALS_END),
        "post_goals": t >= GOALS_END,
    }
    return {k: pa.array(v.to_numpy()) for k, v in m.items()}


def split(path, batch_size: int = 20_000) -> dict[str, int] | None:
    f = pq.ParquetFile(path)
    if "time" not in f.schema_arrow.names:
        return None
    writers, counts = {}, dict.fromkeys(PERIODS, 0)
    try:
        for p in PERIODS:
            (CLEAN_DIR / p).mkdir(parents=True, exist_ok=True)
            writers[p] = pq.ParquetWriter(CLEAN_DIR / p / path.name, f.schema_arrow, compression="zstd")
        for batch in f.iter_batches(batch_size=batch_size):
            for p, mask in masks(batch).items():
                part = batch.filter(mask)
                counts[p] += part.num_rows
                writers[p].write_batch(part, row_group_size=batch_size)
    finally:
        for w in writers.values():
            w.close()
    total = sum(counts.values())
    if total != f.metadata.num_rows:  # null/unparseable times would fall through every mask
        raise ValueError(f"{path.name}: {f.metadata.num_rows - total} rows with no period")
    return counts


if __name__ == "__main__":
    for p in sorted(ORIG_DIR.glob("*.pq")):
        print(p.name, split(p))
