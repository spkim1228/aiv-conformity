"""Agreement between your labels and model scores (or a second labeller's CSV).

  python -m aiv_conformity.analysis.label.agreement datastore/cooked/analysis/labels/dev.csv datastore/cooked/analysis/scores_v2
  python -m aiv_conformity.analysis.label.agreement datastore/cooked/analysis/labels/dev.csv other_person_dev.csv

Per metric, overall and per source: n, Spearman, quadratic weighted kappa, exact and within-1 agreement,
Spearman of each rater with text length, and the score distributions.
Per flag (0/1): n, Cohen's kappa, exact agreement, and the share each rater flagged 1. Rows blank on either side are skipped.
The metric tables are then repeated for rows where rater a set info == 0 (not purely informational), so the
neutral, factual texts that are easy to agree on don't inflate the numbers.
Model rows count only if status == ok and not maybe_truncated.
--side-by-side OUT.csv also writes every matched row with both raters' labels next to each other, biggest
metric gap first.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aiv_conformity.analysis.score import ANALYSIS_DIR, FLAGS, LABELS, METRICS

LEVELS = np.arange(1, 6)


def rho(a: pd.Series, b: pd.Series) -> float:
    """Spearman without scipy: Pearson on average ranks."""
    return a.rank().corr(b.rank())


def qwk(a: np.ndarray, b: np.ndarray) -> float:
    o = pd.crosstab(pd.Categorical(a, LEVELS), pd.Categorical(b, LEVELS), dropna=False).to_numpy(float)
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    w = (LEVELS[:, None] - LEVELS[None, :]) ** 2
    den = (w * e).sum()
    return np.nan if den == 0 else 1 - (w * o).sum() / den


def kappa(a: pd.Series, b: pd.Series) -> float:
    """Cohen's kappa for 0/1 labels."""
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


def load_labels(path) -> pd.DataFrame:
    # reindex: label CSVs exported before a flag existed lack its column; treat it as unlabelled.
    return pd.read_csv(path).reindex(columns=["label_id", "text", *LABELS])


def load_model(scores_dir, key: pd.DataFrame) -> pd.DataFrame:
    d = pd.concat(pd.read_parquet(p) for p in sorted(Path(scores_dir).glob("part-*.pq")))
    d = d.drop_duplicates(["source", "id"], keep="last")
    d = d[(d["status"] == "ok") & ~d["maybe_truncated"].fillna(False)]
    d = d.reindex(columns=["source", "id", *LABELS])
    return key[["label_id", "source", "id"]].merge(d, on=["source", "id"])[["label_id", *LABELS]]


def stats(g: pd.DataFrame, metric: str) -> pd.Series:
    a, b, n_chars = g[f"{metric}_a"], g[f"{metric}_b"], g["chars"]
    return pd.Series({
        "n": len(g),
        "spearman": rho(a, b),
        "qwk": qwk(a.to_numpy(), b.to_numpy()),
        "exact": (a == b).mean(),
        "within1": ((a - b).abs() <= 1).mean(),
        "len_rho_a": rho(a, n_chars),
        "len_rho_b": rho(b, n_chars),
    })


def metric_tables(d: pd.DataFrame, suffix: str = "") -> None:
    for m in METRICS:
        g = d.dropna(subset=[f"{m}_a", f"{m}_b"])
        if g.empty:
            print(f"## {m}{suffix}: no rows labelled on both sides\n")
            continue
        table = pd.concat({"ALL": stats(g, m), **{s: stats(x, m) for s, x in g.groupby("source")}}, axis=1).T
        dist = pd.DataFrame({side: g[f"{m}_{side}"].value_counts().reindex(LEVELS, fill_value=0) for side in "ab"}).T
        print(f"## {m}{suffix}\n{table.round(2).to_string()}\n\ndistribution\n{dist.to_string()}\n")


def side_by_side(d: pd.DataFrame, out) -> None:
    cols = [f"{label}_{side}" for label in LABELS for side in "ab"]
    s = d[["label_id", "source", "chars", *cols, "text"]].copy()
    s.insert(3, "max_gap", pd.concat([(d[f"{m}_a"] - d[f"{m}_b"]).abs() for m in METRICS], axis=1).max(axis=1))
    s.sort_values(["max_gap", "label_id"], ascending=[False, True]).to_csv(out, index=False)
    print(f"side-by-side: {len(s)} rows -> {out}\n")


def main(labels, against, key_path, out=None) -> None:
    a = load_labels(labels)
    key = pd.read_parquet(key_path)
    against = Path(against)
    b = load_labels(against).drop(columns="text") if against.suffix == ".csv" else load_model(against, key)
    d = a.merge(b, on="label_id", suffixes=("_a", "_b")).merge(key[["label_id", "source"]], on="label_id", how="left")
    d["chars"] = d["text"].str.len()
    print(f"a = {labels}\nb = {against}\n")
    if out:
        side_by_side(d, out)
    metric_tables(d)
    for f in FLAGS:
        g = d.dropna(subset=[f"{f}_a", f"{f}_b"])
        if g.empty:
            print(f"## {f} (flag): no rows labelled on both sides\n")
            continue
        def fstats(x):
            a, b = x[f"{f}_a"], x[f"{f}_b"]
            return pd.Series({"n": len(x), "kappa": kappa(a, b), "exact": (a == b).mean(),
                              "share_a": a.mean(), "share_b": b.mean()})
        table = pd.concat({"ALL": fstats(g), **{s: fstats(x) for s, x in g.groupby("source")}}, axis=1).T
        print(f"## {f} (flag)\n{table.round(2).to_string()}\n")
    # Rater a's info flag decides the subset; conditioning on both raters would favour rows they already agree on.
    print("# Rows where a says info == 0 (not purely informational)\n")
    metric_tables(d[d["info_a"] == 0], suffix=" | info_a == 0")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", help="your filled-in dev.csv or holdout.csv")
    ap.add_argument("against", help="a score.py --out directory, or another labeller's CSV")
    ap.add_argument("--key", default=str(ANALYSIS_DIR / "labels" / "key.pq"))
    ap.add_argument("--side-by-side", metavar="OUT.csv", help="write each row's labels from both raters to this CSV")
    a = ap.parse_args()
    main(a.labels, a.against, a.key, a.side_by_side)
