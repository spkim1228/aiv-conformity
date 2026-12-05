import pandas as pd

from aiv_conformity import ROOT_PATH

GOALS_START = pd.Timestamp("2026-07-06", tz="UTC")
GOALS_END = pd.Timestamp("2026-11-10", tz="UTC")

COOKED_DIR = ROOT_PATH / "datastore" / "cooked"
CLEAN_DIR = COOKED_DIR / "cleaned"


def split(path) -> None:
    df = pd.read_parquet(path)
    if "time" not in df.columns:
        return
    t = pd.to_datetime(df["time"], format="ISO8601", utc=True)
    for name, mask in {
        "pre_goals": t < GOALS_START,
        "during_goals": (t >= GOALS_START) & (t < GOALS_END),
        "post_goals": t >= GOALS_END,
    }.items():
        out = COOKED_DIR / name
        out.mkdir(parents=True, exist_ok=True)
        df[mask].to_parquet(out / path.name, index=False)


if __name__ == "__main__":
    for p in sorted(CLEAN_DIR.glob("*.pq")):
        print(p)
        split(p)
