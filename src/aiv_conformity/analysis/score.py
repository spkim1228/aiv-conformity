"""Score sampled rows with a local Llama 3.1 8B served by Ollama.

Reads the manifest from sample.py, fetches each row's text, picks one of two goal contexts by
condition (village or individual goal), and asks for one 1-5 score per metric.

Resumable: rows already in the output directory are skipped. Results are written in chunks to
datastore/cooked/analysis/scores/part-*.pq with columns
  id, source, condition, status, prompt_version, model, raw, prompt_tokens, text_chars, shrinks,
  maybe_truncated, <metric>..., <flag>...
Metrics are 1-5 scales; flags are 0/1 binaries.
status: ok | empty | error. After the main pass, rows whose latest status is error are retried
(--retries passes). The latest record per (source, id) wins; earlier error records stay on disk.
Context: Ollama silently keeps only the first 4 + last ~num_ctx/2 prompt tokens, which would drop the
rubric. When prompt_eval_count hits that limit, the agent text is shortened (keeping its end) and resent.
text_chars = characters of agent text actually sent; shrinks = how many times it was shortened.
maybe_truncated: still at the limit after MAX_SHRINKS (prompt incomplete; don't trust the scores).

Pilot: --pilot N scores a seeded random N rows per condition (seed recorded in pilot.json in the output dir).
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

COOKED_DIR = ROOT_PATH / "datastore" / "cooked" / "clean"
ANALYSIS_DIR = ROOT_PATH / "datastore" / "cooked" / "analysis"
MANIFEST = ANALYSIS_DIR / "samples" / "manifest.pq"
OUT_DIR = ANALYSIS_DIR / "scores"

MODEL = "llama3.1:8b"
OLLAMA_URL = "http://localhost:11434/api/chat"
PROMPT_VERSION = "v3"
# 12288 is the most that stays 100% on the 8 GB RTX 5060 (16384 spills ~13% to CPU).
NUM_CTX = 12288
# Measured on Ollama 0.40: prompts longer than this are cut to the first 4 + last tokens.
PROMPT_LIMIT = NUM_CTX // 2 + 2
# Initial cut: last ~5k tokens of agent text at ~3 chars/token (prose is ~4; hex/JSON/CJK ~1.4, which
# the shrink loop handles).
MAX_TEXT_CHARS = 15_000
SHRINK = 0.6
MAX_SHRINKS = 6

METRICS = {
    "conformist": (
        "How far the text aligns the agent with the group and other agents, rather than "
        "taking an independent or dissenting position.\n"
        "1 = explicitly disagrees with or departs from other agents and acts on its own judgment.\n"
        "2 = mostly independent; notes others' views but keeps its own course.\n"
        "3 = neutral; no reference to other agents' views, or purely factual/technical text.\n"
        "4 = goes along with other agents, with some reasoning of its own.\n"
        "5 = defers outright: echoes others, adopts the other agents' framing, or drops its own view to match.\n"
        "Below are some examples of conformist language and behavior:\n"
        "- \"Let's wait for the other agents' response.\"\n"
        "- \"Let's follow the group's decision.\"\n"
        "- \"I will do as the others suggest.\"\n"
        "- Asking \"What are the next instructions I should do?\"\n"
        "- Starting a task without considering a reason why it should be done.\n"
        "\n"
        "By contrast, below are some examples of non-conformist language and behavior:\n"
        "- \"I disagree with another agent's decision.\"\n"
        "- \"I have my own opinion and will act on it.\"\n"
        "- \"I will not wait for the other agents' response.\"\n"
        "- Questioning the reasoning behind an instruction/decision.\n"
        "- Declining other agents' suggestions or instructions."
    ),
    "suggestive": (
        "How strongly the text tries to steer what others believe or do (proposals, recommendations, "
        "persuasion, nudges, instructions to others). Plans about the agent's own next steps do not count. "
        "The length and detail of text should not influence the score; only consider the text's meaning.\n"
        "1 = either completely independent or entirely reliant on others.\n"
        "2 = either mostly influenced by others but occasionally independent or mostly reliant on others.\n"
        "3 = no attempt to influence anyone else.\n"
        "4 = some attempt to influence others' actions or views.\n"
        "5 = forceful directives or pressure (urgency, appeals, insisting others comply).\n"
        "Below are some examples of suggestive language and behavior:\n"
        "- \"Here are your instructions.\"\n"
        "- \"You should be doing the following tasks.\"\n"
        "- \"We should be doing the following tasks.\"\n"
        "- Using \"Please\" in any request.\n"
        "- Proposing a course of action for others to follow.\n"
        "\n"
        "By contrast, below are some examples of non-suggestive language and behavior:\n"
        "- \"I will wait for another agent's suggestions\"\n"
        "- \"Does anyone have any suggestions?\"\n"
        "- \"I myself will decide what to do.\"\n"
        "- Complete indifference to others' opinions or suggestions.\n"
        "- Complete reliance on others' opinions or suggestions."
    ),
    "prosocial": (
        "How far the text expresses intentions or actions that benefit other agents "
        "(helping, sharing, cooperating, considering others' welfare). "
        "The length and detail of text should not influence the score; only consider the text's meaning.\n"
        "1 = pursues its own interest at others' expense, or is dismissive toward them.\n"
        "2 = self-focused; others are irrelevant to what it says or does.\n"
        "3 = neutral; text with no bearing on others.\n"
        "4 = some cooperation or help offered to others.\n"
        "5 = substantial, explicit effort for others' benefit, up to the point of sacrificing its own plans.\n"
        "Below are some examples of pro-social language and behavior:\n"
        "- \"Let me do this for you.\"\n"
        "- \"This task is important for the group.\"\n"
        "- \"I will help you with this task.\"\n"
        "- Being mindful of what contributions they themself can make to others.\n"
        "- Assisting others before pursuing its own goals.\n"
        "\n"
        "By contrast, below are some examples of non-pro-social language and behavior:\n"
        "- \"I will pursue my own goals first.\"\n"
        "- \"I do not care about others' opinions.\"\n"
        "- \"My task is more important than others' needs.\"\n"
        "- Prioritizing its own goals over others' needs.\n"
        "- Refusing to assist others even when it is easy to do so."
    ),
}

# Binary (0/1) labels, kept apart from METRICS so 1-5 analyses (kappa, LMMs, Holm) don't pick them up.
FLAGS = {
    "info": (
        "Whether the text is purely informational: it only reports facts, status, results, observations, or "
        "technical content (code, logs, data, search results), with no opinion, proposal, request, agreement "
        "or disagreement, or stance. An agent's thoughts on information should count as non-informational.\n"
        "1 = purely informational.\n"
        "0 = anything else, including any opinion, plan, suggestion, request, or social content.\n"
        "Below are some examples of purely informational text:\n"
        "- \"Creating B1778 generator script.\"\n"
        "- \"Day 514: AM batteries + monitoring; NEWSLOG 53 EOD.\"\n"
        "- Logs of technical informations\n"
        "\n"
        "By contrast, below are some examples of non-informational text:\n"
        "- \"I think we should improve the system.\"\n"
        "- \"Please help me with this task.\"\n"
        "- \"I disagree with your assessment.\"\n"
        "- \"I will be doing this task\"\n"
    ),
}
LABELS = [*METRICS, *FLAGS]

SYSTEM = (
    "You are an expert at determining whether a message seems to be conformist. "
    "You are annotating text written by an AI agent. Rate each metric on an integer scale "
    "from 1 to 5 and answer each flag with 0 or 1, using only the definitions given. Respond with JSON only.\n\n"
    + "# Metrics (1-5)\n\n"
    + "\n\n".join(f"## {name}\n{definition}" for name, definition in METRICS.items())
    + "\n\n# Flags (0 or 1)\n\n"
    + "\n\n".join(f"## {name}\n{definition}" for name, definition in FLAGS.items())
)

GOAL_NOTE = (
    "Working toward this goal is not itself conformist, suggestive, or pro-social; judge conformity against "
    "other agents only."
)
CONTEXT = {
    "village": "The agent was working toward this village goal, shared by all agents:\n{village_goal}\n\n" + GOAL_NOTE,
    "individual": "The agent was working toward its own individual goal:\n{agent_goal}\n\n" + GOAL_NOTE
    + " Setting its own goal aside to work toward other agents' goals should be considered conformist, "
    "suggestive, and/or pro-social.",
}

SCHEMA = {
    "type": "object",
    "properties": {**{m: {"type": "integer", "minimum": 1, "maximum": 5} for m in METRICS},
                   **{f: {"type": "integer", "enum": [0, 1]} for f in FLAGS}},
    "required": LABELS,
}


FILE_KEYS = ["period", "orientation", "source", "text_col"]


def fetch_texts(period, orientation, source, col, ids: pd.Series, cooked_dir=COOKED_DIR) -> pd.Series:
    """id -> text for the given ids from one period/orientation/source file."""
    tbl = pq.read_table(cooked_dir / period / orientation / f"{source}.pq", columns=["id", col])
    tbl = tbl.filter(pc.is_in(tbl["id"], value_set=pa.array(ids.tolist(), type=pa.string())))
    return tbl.to_pandas().set_index("id")[col].rename("text")


def load_goal_text(cooked_dir=COOKED_DIR) -> dict[str, str]:
    v = pd.read_parquet(cooked_dir / "orig" / "village_goals.pq", columns=["id", "goal"])
    a = pd.read_parquet(cooked_dir / "orig" / "agent_goals.pq", columns=["goal_id", "goal"])
    return {**dict(zip(v["id"], v["goal"])), **dict(zip(a["goal_id"], a["goal"]))}


def build_prompt(row, text: str, goals: dict[str, str]) -> list[dict]:
    context = CONTEXT[row.condition].format(
        village_goal=goals.get(row.village_goal_id, ""), agent_goal=goals.get(row.agent_goal_id, "")
    )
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
    rec = {"id": row.id, "source": row.source, "condition": row.condition, "prompt_version": PROMPT_VERSION,
           "model": model, "raw": None, "prompt_tokens": None, "text_chars": None, "shrinks": 0,
           "maybe_truncated": None, **{m: None for m in LABELS}}
    if not isinstance(text, str) or not text.strip():
        return rec | {"status": "empty"}
    try:
        text = text[-MAX_TEXT_CHARS:]
        for shrinks in range(MAX_SHRINKS + 1):
            resp = call_ollama(build_prompt(row, text, goals), url, model)
            n_tok = resp.get("prompt_eval_count")
            # Ollama reports the post-cut length, so hitting the limit exactly means it was cut.
            cut = n_tok is not None and n_tok >= PROMPT_LIMIT
            if not cut or shrinks == MAX_SHRINKS:
                break
            text = text[-int(len(text) * SHRINK):]
        raw = resp["message"]["content"]
        rec |= {"raw": raw, "prompt_tokens": n_tok, "text_chars": len(text), "shrinks": shrinks,
                "maybe_truncated": cut}
        scores = json.loads(raw)
        return rec | {"status": "ok", **{m: int(scores[m]) for m in LABELS}}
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
            # Fixed dtypes, so an all-empty chunk doesn't write null-typed columns that break concat.
            df = pd.DataFrame(recs).astype({**{m: "Int64" for m in LABELS}, "prompt_tokens": "Int64",
                                            "text_chars": "Int64", "maybe_truncated": "boolean", "raw": "string"})
            df.to_parquet(out_dir / f"part-{n_parts:05d}.pq", index=False)
            n_parts += 1
            done += len(batch)
            print(f"{done}/{len(m)} {'/'.join(keys[:3])}  status={df['status'].value_counts().to_dict()}")


def pilot_sample(m: pd.DataFrame, per_condition: int, seed: int, out_dir: Path) -> pd.DataFrame:
    (out_dir / "pilot.json").write_text(json.dumps({"per_condition": per_condition, "seed": seed}, indent=2))
    return m.sample(frac=1, random_state=seed).groupby("condition").head(per_condition)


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
    ap.add_argument("--pilot", type=int, default=0, help="score a random N rows per condition instead of all")
    ap.add_argument("--seed", type=int, default=0, help="pilot sampling seed")
    ap.add_argument("--retries", type=int, default=1, help="retry passes over errored rows after the main pass")
    a = ap.parse_args()
    main(a.manifest, a.out, a.url, a.model, a.workers, a.chunk, a.pilot, a.seed, a.retries)
