"""Aggregate scores to agent x period x source x orientation cells.

Counts only rows whose latest record is status == ok and not maybe_truncated. Per metric and flag: mean, sd, n (a flag's mean is the share of rows flagged 1).
Also n_sampled (manifest rows in the cell) and cell_rows (rows available before sampling).

  python -m aiv_conformity.analysis.label.aggregate --scores datastore/cooked/analysis/scores_full --manifest datastore/cooked/analysis/samples/manifest.pq
Writes <scores>/aggregate.pq and .csv unless --out is given.
"""

import argparse
from pathlib import Path

import pandas as pd

from aiv_conformity.analysis.score import LABELS, MANIFEST

CELL = ["agent_id", "period", "source", "orientation"]


def main(scores, manifest, out) -> None:
    m = pd.read_parquet(manifest)
    d = pd.concat(pd.read_parquet(p) for p in sorted(Path(scores).glob("part-*.pq")))
    d = d.drop_duplicates(["source", "id"], keep="last")
    d = d[(d["status"] == "ok") & ~d["maybe_truncated"].fillna(False)]
    d = m.merge(d[["source", "id", *LABELS]], on=["source", "id"], how="left")
    agg = d.groupby(CELL).agg(
        n_sampled=("id", "size"),
        cell_rows=("cell_rows", "first"),
        **{f"{mt}_{f}": (mt, f) for mt in LABELS for f in ["mean", "std", "count"]},
    ).reset_index()
    agg = agg.rename(columns={f"{mt}_count": f"{mt}_n" for mt in LABELS}).rename(
        columns={f"{mt}_std": f"{mt}_sd" for mt in LABELS})
    out = Path(out) if out else Path(scores) / "aggregate.pq"
    agg.to_parquet(out, index=False)
    agg.to_csv(out.with_suffix(".csv"), index=False)
    print(f"{len(agg)} cells -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, help="score.py --out directory")
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    main(a.scores, a.manifest, a.out)
