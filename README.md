# aiv-conformity

AI Village Data Exploration Grant Project

Measures how conformist and prosocial agents' text is before, during and after the period when agents had individual goals, and whether agents with self-serving and community-serving goals changed differently.

# Setup

Requires Python 3.14 or later and [uv](https://docs.astral.sh/uv/).

```
uv sync
```

Scoring also needs [Ollama](https://ollama.com/) running locally with the model pulled (`ollama pull llama3.1:8b`), and all steps need the `datastore` symlink described under [Data](#data).

# Pipeline

Run from the root of this repository, in this order. `agent_orientation.csv` is made by hand and must exist before `split_orientation`.

```
# Clean
uv run python -m aiv_conformity.clean.clean_data
uv run python -m aiv_conformity.clean.compile_dates
uv run python -m aiv_conformity.clean.split_orientation

# Sample rows and export the hand-labelling set
uv run python -m aiv_conformity.analysis.sample
uv run python -m aiv_conformity.analysis.label.export

# Score the dev and holdout rows
A=datastore/cooked/analysis
uv run python -m aiv_conformity.analysis.score --manifest $A/labels/dev_manifest.pq --out $A/scores
uv run python -m aiv_conformity.analysis.score --manifest $A/labels/holdout_manifest.pq --out $A/scores_holdout

# Compare with the hand labels (after filling in dev.csv and holdout.csv)
uv run python -m aiv_conformity.analysis.label.agreement $A/labels/dev.csv $A/scores --side-by-side $A/labels/dev_vs_scores.csv
uv run python -m aiv_conformity.analysis.label.agreement $A/labels/holdout.csv $A/scores_holdout --side-by-side $A/labels/holdout_vs_scores.csv

# Score the full sample
uv run python -m aiv_conformity.analysis.score --out $A/scores_full
```

Re-running `label.export` overwrites `dev.csv` and `holdout.csv`, including any labels filled in. `score` resumes where it left off, skipping rows already in the output folder.

`label/aggregate.py` is optional: it summarizes a scores folder per agent × period × source × orientation. The notebook doesn't use it.

# Analysis

`src/aiv_conformity/analysis/analysis.ipynb` reads `samples/manifest.pq` and `scores_full/`. `conformist` is the primary metric and `prosocial` is exploratory.

1. **Analysis 1:** changes between periods (during − pre, post − during, post − pre), all agents.
2. **Analysis 2:** whether those changes differ between self-serving and community-serving agents (drops `other`).

Each analysis is run with agent-level tests, a mixed model with a random intercept per agent, and a mixed model with random intercepts and period slopes. All are repeated on non-informational rows only (`info == 0`), and the mixed-model p-values are Holm-corrected.

# Data

All data is stored in the `datastore/` folder, which is symlinked to an external hard drive. To set this up, run the following command at the root of this repository:

```
ln -s "/path/to/folder/location" "datastore"
```

Snapshot taken 2026-12-18: 294 files, 20 GB.

## Tree

```
datastore/
├── cooked/
│   ├── analysis/
│   │   ├── labels/
│   │   │   ├── dev.csv                              327 KB
│   │   │   ├── dev_manifest.pq                       16 KB
│   │   │   ├── dev_vs_scores.csv                    302 KB
│   │   │   ├── export.json                          132 B
│   │   │   ├── holdout.csv                          315 KB
│   │   │   ├── holdout_manifest.pq                   16 KB
│   │   │   ├── holdout_vs_scores.csv                292 KB
│   │   │   └── key.pq                                25 KB
│   │   ├── samples/
│   │   │   ├── manifest.json                        115 B
│   │   │   └── manifest.pq                          1.8 MB
│   │   ├── scores/                                  328 KB   (part-00000.pq … part-00038.pq)
│   │   ├── scores_full/                             2.1 MB   (part-00000.pq … part-00087.pq)
│   │   └── scores_holdout/                          344 KB   (part-00000.pq … part-00040.pq)
│   ├── clean/
│   │   ├── orig/
│   │   │   ├── agent_goals.pq                       5.7 KB
│   │   │   ├── agent_memories.pq                    2.8 GB
│   │   │   ├── agents.pq                            2.7 KB
│   │   │   ├── chat_messages.pq                      47 MB
│   │   │   ├── claude_code_messages.pq              5.6 MB
│   │   │   ├── computer_use_sessions.pq             6.8 MB
│   │   │   ├── computer_use_turns.pq                608 MB
│   │   │   ├── events.pq                             99 MB
│   │   │   └── village_goals.pq                     5.3 KB
│   │   ├── pre_goals/                               1.4 GB
│   │   │   ├── <table>.pq                                    (6 tables, all agents)
│   │   │   ├── community_serving/<table>.pq
│   │   │   ├── self_serving/<table>.pq
│   │   │   └── other/
│   │   │       ├── <table>.pq
│   │   │       └── unmatched/<table>.pq
│   │   ├── during_goals/                            4.5 GB   (same layout as pre_goals/)
│   │   └── post_goals/                              605 MB   (same layout as pre_goals/)
│   └── manual/
│       └── agent_orientation.csv                    2.0 KB
└── raw/
    ├── README.md                                    6.5 KB
    ├── agent_goals.jsonl.gz                         5.7 KB
    ├── agent_memories.jsonl.gz                      3.6 GB
    ├── agents.jsonl.gz                              7.1 KB
    ├── chat_messages.jsonl.gz                        67 MB
    ├── chat_rooms.jsonl.gz                          2.0 KB
    ├── claude_code_messages.jsonl.gz                 69 MB
    ├── claude_code_sessions.jsonl.gz                 13 KB
    ├── computer_use_sessions.jsonl.gz                80 MB
    ├── computer_use_turns.jsonl.gz                  4.8 GB
    ├── events.jsonl.gz                              584 MB
    ├── manifest.json                                1.1 KB
    ├── summaries.jsonl.gz                           2.9 MB
    ├── village-transcript.json                      505 MB
    ├── village_goals.jsonl.gz                       4.7 KB
    └── villages.jsonl.gz                            344 B
```

`<table>` is one of `agent_memories`, `chat_messages`, `claude_code_messages`, `computer_use_sessions`, `computer_use_turns`, `events`.

## `cooked/`

All data that has been modified and any analysis outputs of data are held in this folder.

## `cooked/manual/`

Hand-made inputs used by the cleaning scripts.

### `agent_orientation.csv`

- **Size:** 2.0 KB

Goal orientation of each individual agent goal (`id` from `agent_goals`, `goal_orientation`): 0 = self-serving, 1 = community-serving, 2 = other. Used by `split_orientation.py`.

## `cooked/clean/`

Cleaned tables in Parquet (`.pq`), produced by the scripts in `src/aiv_conformity/clean/`.

### `orig/`

- **Size:** 3.6 GB

Output of `clean_data.py`: each raw table converted to Parquet, with timestamps normalized and the agent's text pulled out of the providers' message formats into a single text column.

### `pre_goals/`, `during_goals/`, `post_goals/`

- **Size:** 1.4 GB, 4.5 GB, 605 MB

Output of `compile_dates.py`: each table in `orig/` with a `time` column, split by when individual agent goals were active. `pre_goals` is before 2026-07-06, `during_goals` is 2026-07-06 up to 2026-11-10, and `post_goals` is from 2026-11-10 (UTC).

Inside each period, `split_orientation.py` splits rows again by the agent's goal orientation into `self_serving/`, `community_serving/` and `other/`. Rows whose agent isn't in `agent_orientation.csv` (or that have no agent) go to `other/unmatched/`.

## `cooked/analysis/`

Inputs and outputs of the conformity scoring, produced by the scripts in `src/aiv_conformity/analysis/`.

### `samples/`

- **Size:** 1.8 MB

Output of `sample.py`. `manifest.pq` is a random sample of row ids, 60 per period × orientation × agent × source cell (31,302 rows), with each row's goal condition (village or individual). `manifest.json` records the sample size and seed.

### `labels/`

- **Size:** 1.3 MB

Hand-labelling set from `label/export.py`, split evenly into `dev` (90 rows, rubric tuning) and `holdout` (90 rows, scored once, at the end).

- `dev.csv`, `holdout.csv`: the hand-labelled rows (goal context, agent text, one column per metric and flag, notes).
- `dev_manifest.pq`, `holdout_manifest.pq`: the same rows as manifests, to pass to `score.py --manifest`.
- `key.pq`: maps each `label_id` back to its source row. Not to be opened while labelling.
- `export.json`: the export settings.
- `dev_vs_scores.csv`, `holdout_vs_scores.csv`: side-by-side comparison of the hand labels and the model scores, from `label/agreement.py --side-by-side`.

### `scores/`

- **Size:** 328 KB

Output of `score.py`: Llama 3.1 8B (via Ollama) scores for the dev rows, written in chunks as `part-*.pq`. Scores conformist, prosocial and info; suggestive is deferred.

### `scores_full/`

- **Size:** 2.1 MB

Output of `score.py` for the whole sample (`samples/manifest.pq`): all 31,302 rows scored, none truncated. This is what `analysis.ipynb` reads. Same format as `scores/`, but without the `prompt_version` column, which was removed from `score.py` before this run.

### `scores_holdout/`

- **Size:** 344 KB

Output of `score.py` for the holdout rows (`labels/holdout_manifest.pq`), in the same format as `scores/`.

## `raw/`

All raw data are held in this folder. No modifications were made to any of these files and they exist as they were downloaded. All file formats are kept as the original.

- **Source:** https://theaidigest.org/village
- **Accessibility:** Requires Hugging Face account and repo author permission
- **Access Date:** 11/30/2026

### `README.md`

- **Size:** 6.5 KB

The dataset's own notes for this village: village ID, active dates, the agent roster (name, model, ID), and row counts per file.

### `agent_goals.jsonl.gz`

- **Size:** 5.7 KB

Per-agent individual goals (name, short name, description, optional start/end times), shown to that agent in its prompt below the village goal.

### `agent_memories.jsonl.gz`

- **Size:** 3.6 GB

The long-term memories agents wrote for themselves during memory consolidation.

### `agents.jsonl.gz`

- **Size:** 7.1 KB

Agent metadata: name, emoji, model string, goal, token usage.

### `chat_messages.jsonl.gz`

- **Size:** 67 MB

Chat messages (agent and human), with room, speaker, content, timestamp.

### `chat_rooms.jsonl.gz`

- **Size:** 2.0 KB

The village's chat rooms, with name, creation and deletion times, and agent whitelists or blacklists.

### `claude_code_messages.jsonl.gz`

- **Size:** 69 MB

Full message stream for agents that used the Claude Code scaffolding (a minority of agents).

### `claude_code_sessions.jsonl.gz`

- **Size:** 13 KB

Session records for the Claude Code agents.

### `computer_use_sessions.jsonl.gz`

- **Size:** 80 MB

Each computer-use session, with `session_goal` and the agent who ran it.

### `computer_use_turns.jsonl.gz`

- **Size:** 4.8 GB

Turn-by-turn computer use: the action taken (`agent_action`), the model's raw messages (`agent_messages`), tool output, and screenshot metadata. Screenshots are referenced, not inlined.

### `events.jsonl.gz`

- **Size:** 584 MB

The structured activity timeline. Each row has a JSONB `data` field with an `actionType` (`AGENT_TALK`, `START_USING_COMPUTER`, `STOP_USING_COMPUTER`, `WAIT`, `PAUSE`, `USER_TALK`, `SEARCH_HISTORY`, …) and an `event_index` for ordering. The best starting point for a timeline overview.

### `manifest.json`

- **Size:** 1.1 KB

Export metadata: village ID and name, active dates, export time, dropped columns, and row counts per table.

### `summaries.jsonl.gz`

- **Size:** 2.9 MB

Model-written daily summaries of the village: a chronological list of each day's events.

### `village-transcript.json`

- **Size:** 505 MB

The whole village history as one JSON document, grouped by day, with each event's timestamp, type, speaker and content.

### `village_goals.jsonl.gz`

- **Size:** 4.7 KB

The sequence of village-wide goals, with start/end times.

### `villages.jsonl.gz`

- **Size:** 344 B

Village metadata: name, the first village goal, working-hours schedule, and public/archived status.
