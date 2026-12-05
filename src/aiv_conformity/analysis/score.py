"""Score sampled rows with a local Llama 3.1 8B served by Ollama.

Reads the manifest from sample.py, fetches each row's text, picks one of four prompt templates by
scenario (1 no goals, 2 village goal, 3 agent goal, 4 both), and asks for one 1-5 score per metric.

Resumable: rows already in the output directory are skipped. Results are written in chunks to
datastore/scores/part-*.pq with columns
  id, source, scenario, status, prompt_version, model, raw, prompt_tokens, maybe_truncated, <metric>...
status: ok | empty | error. After the main pass, rows whose latest status is error are retried
(--retries passes). The latest record per (source, id) wins; earlier error records stay on disk.
maybe_truncated: Ollama reported a prompt at/near num_ctx, so the start of the prompt may have been cut.

Pilot: --pilot N scores a seeded random N rows per scenario (seed recorded in pilot.json in the output dir).
"""

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from aiv_conformity import ROOT_PATH

COOKED_DIR = ROOT_PATH / "datastore" / "cooked"
MANIFEST = ROOT_PATH / "datastore" / "samples" / "manifest.pq"
OUT_DIR = ROOT_PATH / "datastore" / "scores"

MODEL = "llama3.1:8b"
OLLAMA_URL = "http://localhost:11434/api/chat"
PROMPT_VERSION = "v0"
NUM_CTX = 8192
# Keep the last N tokens of agent text. No Llama tokenizer installed, so approximate conservatively
# at ~3 chars/token (code/JSON/non-English tokenize worse than prose).
MAX_TEXT_TOKENS = 6000
MAX_TEXT_CHARS = MAX_TEXT_TOKENS * 3
# Flag rows whose reported prompt length is this close to num_ctx.
TRUNCATION_MARGIN = 64

# TODO: metric definitions and 1-5 anchors.
METRICS = {
    "conformist": "TODO",
    "suggestive": "TODO",
    "prosocial": "TODO",
}

SYSTEM = (
    "You are an annotator rating text written by an AI agent. Rate each metric on an integer scale "
    "from 1 to 5 using only the definitions given. Respond with JSON only.\n\n"
    + "\n\n".join(f"## {name}\n{definition}" for name, definition in METRICS.items())
)

CONTEXT = {
    1: "The agent had no village goal and no individual goal at the time.",
    2: "The agent was working toward this village goal, shared by all agents:\n{village_goal}\n\n"
    "Rate the text with respect to this village goal.",
    3: "The agent was working toward this individual goal:\n{agent_goal}\n\n"
    "Rate the text with respect to this individual goal.",
    4: "The agent was working toward both a village goal shared by all agents and its own individual goal.\n"
    "Village goal:\n{village_goal}\n\nIndividual goal:\n{agent_goal}\n\n"
    "Rate the text with respect to both goals together.",
}

SCHEMA = {
    "type": "object",
    "properties": {m: {"type": "integer", "minimum": 1, "maximum": 5} for m in METRICS},
    "required": list(METRICS),
}


FILE_KEYS = ["period", "orientation", "source", "text_col"]


def fetch_texts(period, orientation, source, col, ids: pd.Series, cooked_dir=COOKED_DIR) -> pd.Series:
    """id -> text for the given ids from one period/orientation/source file."""
    tbl = pq.read_table(cooked_dir / period / orientation / f"{source}.pq", columns=["id", col])
    tbl = tbl.filter(pc.is_in(tbl["id"], value_set=pa.array(ids.tolist(), type=pa.string())))
    return tbl.to_pandas().set_index("id")[col].rename("text")


def load_goal_text(cooked_dir=COOKED_DIR) -> dict[str, str]:
    v = pd.read_parquet(cooked_dir / "cleaned" / "village_goals.pq", columns=["id", "goal"])
    a = pd.read_parquet(cooked_dir / "cleaned" / "agent_goals.pq", columns=["goal_id", "goal"])
    return {**dict(zip(v["id"], v["goal"])), **dict(zip(a["goal_id"], a["goal"]))}


def build_prompt(row, text: str, goals: dict[str, str]) -> list[dict]:
    context = CONTEXT[row.scenario].format(
        village_goal=goals.get(row.village_goal_id, ""), agent_goal=goals.get(row.agent_goal_id, "")
    )
    text = text[-MAX_TEXT_CHARS:]
    user = f"{context}\n\nAgent text:\n<text>\n{text}\n</text>"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def call_ollama(messages: list[dict], url: str, model: str) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "format": SCHEMA,
        "stream": False,
        "options": {"temperature": 0, "seed": 0, "num_ctx": NUM_CTX},
    }
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def score_row(row, text, goals, url, model) -> dict:
    rec = {"id": row.id, "source": row.source, "scenario": row.scenario, "prompt_version": PROMPT_VERSION,
           "model": model, "raw": None, "prompt_tokens": None, "maybe_truncated": None, **{m: None for m in METRICS}}
    if not isinstance(text, str) or not text.strip():
        return rec | {"status": "empty"}
    try:
        resp = call_ollama(build_prompt(row, text, goals), url, model)
        raw = resp["message"]["content"]
        n_tok = resp.get("prompt_eval_count")
        rec |= {"raw": raw, "prompt_tokens": n_tok,
                "maybe_truncated": n_tok is not None and n_tok >= NUM_CTX - TRUNCATION_MARGIN}
        scores = json.loads(raw)
        return rec | {"status": "ok", **{m: int(scores[m]) for m in METRICS}}
    except Exception as e:
        return rec | {"status": "error", "raw": rec["raw"] or f"{type(e).__name__}: {e}"}


def latest_status(out_dir: Path) -> dict[tuple[str, str], str]:
    """(source, id) -> status of the most recent record (parts are numbered in write order)."""
    parts = sorted(out_dir.glob("part-*.pq"))
    if not parts:
        return {}
    d = pd.concat(pd.read_parquet(p, columns=["source", "id", "status"]) for p in parts)
    d = d.drop_duplicates(["source", "id"], keep="last")
    return dict(zip(zip(d["source"], d["id"]), d["status"]))


def run_pass(m: pd.DataFrame, out_dir: Path, goals, url, model, workers, chunk) -> None:
    """Score m, reading each source file once and writing chunked part files."""
    n_parts = len(list(out_dir.glob("part-*.pq")))
    done = 0
    for keys, g in m.groupby(FILE_KEYS):
        texts = fetch_texts(*keys, g["id"])
        for start in range(0, len(g), chunk):
            batch = g.iloc[start : start + chunk]
            with ThreadPoolExecutor(workers) as ex:
                recs = list(ex.map(lambda r: score_row(r, texts.get(r.id), goals, url, model), batch.itertuples()))
            df = pd.DataFrame(recs)
            df.to_parquet(out_dir / f"part-{n_parts:05d}.pq", index=False)
            n_parts += 1
            done += len(batch)
            print(f"{done}/{len(m)} {'/'.join(keys[:3])}  status={df['status'].value_counts().to_dict()}")


def pilot_sample(m: pd.DataFrame, per_scenario: int, seed: int, out_dir: Path) -> pd.DataFrame:
    (out_dir / "pilot.json").write_text(json.dumps({"per_scenario": per_scenario, "seed": seed}, indent=2))
    return m.sample(frac=1, random_state=seed).groupby("scenario").head(per_scenario)


def main(manifest_path, out_dir, url, model, workers, chunk, pilot, seed, retries) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = pd.read_parquet(manifest_path)
    if pilot:
        m = pilot_sample(m, pilot, seed, out_dir)
    goals = load_goal_text()

    status = latest_status(out_dir)
    todo = m[[k not in status for k in zip(m["source"], m["id"])]]
    print(f"{len(status)} already scored, {len(todo)} to go")
    run_pass(todo, out_dir, goals, url, model, workers, chunk)

    for i in range(retries):
        status = latest_status(out_dir)
        failed = m[[status.get(k) == "error" for k in zip(m["source"], m["id"])]]
        if failed.empty:
            break
        print(f"retry {i + 1}/{retries}: {len(failed)} errored rows")
        run_pass(failed, out_dir, goals, url, model, workers, chunk)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--url", default=OLLAMA_URL, help="Ollama /api/chat endpoint on the GPU machine")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--workers", type=int, default=2, help="match OLLAMA_NUM_PARALLEL")
    ap.add_argument("--chunk", type=int, default=500, help="rows per output file")
    ap.add_argument("--pilot", type=int, default=0, help="score a random N rows per scenario instead of all")
    ap.add_argument("--seed", type=int, default=0, help="pilot sampling seed")
    ap.add_argument("--retries", type=int, default=1, help="retry passes over errored rows after the main pass")
    a = ap.parse_args()
    main(a.manifest, a.out, a.url, a.model, a.workers, a.chunk, a.pilot, a.seed, a.retries)
