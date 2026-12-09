"""Split each date folder (from compile_dates.py) by agent goal orientation.

cooked/clean/<period>/<table>.pq -> cooked/clean/<period>/{self_serving,community_serving,other}/<table>.pq
Rows whose agent isn't in agent_orientation.csv (or has no agent) go to other/unmatched/.
Uses Arrow end-to-end to avoid the pandas memory blowup on agent_memories.
"""

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

from aiv_conformity import ROOT_PATH

COOKED_DIR = ROOT_PATH / "datastore" / "cooked"
CLEAN_DIR = COOKED_DIR / "clean"
PERIODS = ["pre_goals", "during_goals", "post_goals"]
GROUPS = {0: "self_serving", 1: "community_serving", 2: "other"}


def load_orientation() -> dict[str, pa.Array]:
    # CSV is keyed by goal_id; map to agent_id via agent_goals. Orientation is constant per agent.
    o = pcsv.read_csv(
        COOKED_DIR / "manual" / "agent_orientation.csv",
        convert_options=pcsv.ConvertOptions(column_types={"id": pa.string()}),
    ).rename_columns(["goal_id", "goal_orientation"])
    goals = pq.read_table(CLEAN_DIR / "orig" / "agent_goals.pq", columns=["goal_id", "agent_id"])
    o = o.join(goals, "goal_id").group_by("agent_id").aggregate(
        [("goal_orientation", "min"), ("goal_orientation", "max")]
    )
    if not pc.all(pc.equal(o["goal_orientation_min"], o["goal_orientation_max"])).as_py():
        raise ValueError("agent with conflicting orientations across goals")
    return {
        name: pc.filter(o["agent_id"], pc.equal(o["goal_orientation_min"], code)).combine_chunks()
        for code, name in GROUPS.items()
    }


def session_agents() -> pa.Table:
    # Use the full cleaned sessions so turns whose session falls in another period still map.
    s = pq.read_table(CLEAN_DIR / "orig" / "computer_use_sessions.pq", columns=["id", "agent_id"])
    return s.rename_columns(["session_id", "agent_id"])


def agent_ids(tbl: pa.Table, sessions: pa.Table) -> pa.ChunkedArray:
    if "agent_id" in tbl.column_names:
        return tbl["agent_id"]
    if "session_id" in tbl.column_names:
        joined = tbl.select(["session_id"]).append_column("_row", pa.array(range(tbl.num_rows)))
        joined = joined.join(sessions, "session_id", join_type="left outer").sort_by("_row")
        return joined["agent_id"]
    raise ValueError(f"no agent_id or session_id in {tbl.column_names}")


def split(path, groups: dict[str, pa.Array], sessions: pa.Table) -> None:
    tbl = pq.read_table(path)
    ids = agent_ids(tbl, sessions)
    matched = pc.is_in(ids, value_set=pa.concat_arrays(list(groups.values())))
    masks = {name: pc.is_in(ids, value_set=v) for name, v in groups.items()}
    masks["other/unmatched"] = pc.invert(pc.fill_null(matched, False))
    for name, mask in masks.items():
        out = path.parent / name
        out.mkdir(parents=True, exist_ok=True)
        pq.write_table(tbl.filter(mask), out / path.name, compression="zstd")


if __name__ == "__main__":
    groups = load_orientation()
    sessions = session_agents()
    for period in PERIODS:
        for p in sorted((CLEAN_DIR / period).glob("*.pq")):
            print(p)
            split(p, groups, sessions)
