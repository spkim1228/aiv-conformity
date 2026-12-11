"""Export a blind labelling set from the manifest.

Draws ~n rows with non-empty text, stratified evenly over source x condition x orientation, and splits
each stratum in half into dev (rubric tuning) and holdout (score once, at the end).

Writes to --out (default datastore/cooked/analysis/labels/):
  dev.csv, holdout.csv   what you label: label_id, context, text, <metric>..., <flag>..., notes. Context and text are
                         exactly what the scorer sends (goal context + end-trimmed text). No source,
                         orientation, period or scores. Rows are shuffled.
  dev_manifest.pq,       manifest rows for each split; pass to score.py --manifest.
  holdout_manifest.pq
  key.pq                 label_id -> split + manifest columns. Don't open it while labelling.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from aiv_conformity.analysis.score import ANALYSIS_DIR, CONTEXT, FILE_KEYS, MANIFEST, LABELS, MAX_TEXT_CHARS, fetch_texts, load_goal_text

OUT_DIR = ANALYSIS_DIR / "labels"
STRATA = ["source", "condition", "orientation"]


def with_text(m: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for keys, g in m.groupby(FILE_KEYS):
        parts.append(g.join(fetch_texts(*keys, g["id"]), on="id"))
    m = pd.concat(parts)
    return m[m["text"].fillna("").str.strip().ne("")]


def draw(m: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Even allocation per stratum (nearest even number, so dev/holdout split equally); thin strata give all."""
    per = max(2, 2 * round(n / m.groupby(STRATA).ngroups / 2))
    # Oversample candidates, since some will have empty text.
    cand = m.sample(frac=1, random_state=seed).groupby(STRATA).head(per * 10)
    s = with_text(cand).sample(frac=1, random_state=seed).groupby(STRATA).head(per)
    s["split"] = s.groupby(STRATA).cumcount().map(lambda i: "dev" if i % 2 == 0 else "holdout")
    return s


def context(row, goals) -> str:
    return CONTEXT[row.condition].format(
        village_goal=goals.get(row.village_goal_id, ""), agent_goal=goals.get(row.agent_goal_id, "")
    )


def main(manifest, out_dir, n, seed) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s = draw(pd.read_parquet(manifest), n, seed).sample(frac=1, random_state=seed).reset_index(drop=True)
    s["label_id"] = [f"L{i:04d}" for i in range(len(s))]
    goals = load_goal_text()
    s["context"] = [context(r, goals) for r in s.itertuples()]
    s["text"] = s["text"].str[-MAX_TEXT_CHARS:]

    s.drop(columns=["text", "context"]).to_parquet(out_dir / "key.pq", index=False)
    blank = {m: "" for m in LABELS} | {"notes": ""}
    for split, g in s.groupby("split"):
        g[["label_id", "context", "text"]].assign(**blank).to_csv(out_dir / f"{split}.csv", index=False)
        g.drop(columns=["text", "context", "label_id", "split"]).to_parquet(out_dir / f"{split}_manifest.pq", index=False)
    (out_dir / "export.json").write_text(json.dumps({"manifest": str(manifest), "n": n, "seed": seed}, indent=2))
    print(s.groupby(["split", *STRATA]).size().unstack("split", fill_value=0).to_string())
    print(f"{len(s)} rows -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("-n", type=int, default=200, help="target total rows (dev + holdout)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.manifest, a.out, a.n, a.seed)
