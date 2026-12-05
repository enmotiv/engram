# Retrieval ablation benchmark

Measures how well Engram retrieves the evidence for a question, and how much
each mechanism contributes, on public long-term conversational memory
datasets. Retrieval only: no answers are generated.

Nothing here downloads data or calls a model provider by default. The
datasets are read from local files you supply; the embedder and the edge
classifier are injectable, and the defaults are offline fakes.

## Configurations

Every ablation is relative to `full`. All configurations except
`single_mode` run Engram in six-axis mode (`ENGRAM_EMBEDDING_MODE=six_axis`),
so the axis mechanisms can be measured; `single_mode` measures the default.

| Name | What runs |
|---|---|
| `full` | Six-axis encoding and convergence scoring, with every `ENGRAM_FLAG_*` at its `config.py` default (env and `.env` ignored): spreading activation, edge decay and pruning on; reconsolidation, retrieval-induced forgetting and the other experimental mechanisms off |
| `all_on` | Every `ENGRAM_FLAG_*` on (recall also asks for attractor settling). Context-scaffolded retrieval has no effect here, because the harness sends no session or time filters |
| `no_spreading` | `full` with `ENGRAM_FLAG_SPREADING_ACTIVATION=false` |
| `no_reconsolidation` | `full` with `ENGRAM_FLAG_RECONSOLIDATION=false` (the default since reconsolidation was switched off; kept for runs with `--flag engram_flag_reconsolidation=true`) |
| `no_edge_decay` | `full` with `ENGRAM_FLAG_EDGE_DECAY=false` |
| `single_vector` | One plain embedding per memory (no axis prefixes), cosine top-k, nothing else |
| `single_mode` | Engram's single embedding mode, written and recalled through Engram (one plain embedding per memory, spreading and the rest at their defaults), without links |
| `cue_axis` | Six axes, ranked by the one axis a keyword rule picks for the question type (`cue_axis_for`), without links |
| `cue_weighted` | Six axes with that axis weighted ×3 in convergence scoring, without links |

**Link classification is a second axis.** Edges between memories come from
the Dreamer's LLM pair classification. `full` and `all_on` run both with
links (`full/links`) and without (`full/nolinks`); the ablations run with
links. With `--classifier none` every Engram run is `/nolinks`.

Per episode, the harness writes the turns once into a template owner. After
each session's turns it runs link classification, under default flags, as a
deployment's Dreamer would shortly after the writes. It then copies the
template, with or without its edges, to a fresh owner per run, so all Engram
runs start from the same data. Before the questions, each run does what the
background jobs would have done over the history: `--decay-cycles`
activation-decay passes, one edge-decay pass and one pruning pass. Each is a
no-op when its flag is off. `--flag NAME=VALUE` changes a default for every
Engram run, and a configuration's own settings still apply on top. The report
lists the flags of every run.

## Usage

```bash
# Offline smoke test: built-in synthetic fixtures, fake embedder, fake classifier.
python -m benchmarks.harness --smoke --dsn postgresql://USER:PASS@localhost:PORT/DB

# Estimate calls, tokens and dollars for a planned run: no database, no network.
python -m benchmarks.harness --dataset locomo --data /data/locomo10.json \
  --embedder provider --classifier provider --dry-run-estimate

# A real run (paid). --max-spend-usd is required with --allow-network.
python -m benchmarks.harness --dataset locomo --data /data/locomo10.json \
  --dsn postgresql://... --embedder provider --classifier provider \
  --allow-network --max-spend-usd 25 --cache /data/bench-cache.sqlite --out results.json
```

`--dsn` must be a throwaway database with the `vector` and `pgcrypto`
extensions: the harness applies migrations and creates and deletes
owners in it. A superuser or the schema owner is simplest.

Options: `--configs` (subset), `--k 1,3,5,10`, `--limit-episodes`,
`--limit-questions`, `--decay-cycles`, `--ef-search` (default 1000; see
caveats), `--per-question`, `--cache` (sqlite file; the default caches in
memory for one run, so each distinct text is embedded once per run).

### Providers, routing and spend

`--embedder provider` and `--classifier provider` send the same requests as
Engram itself: the configured `ENGRAM_EMBEDDING_MODEL` (default
`openai/text-embedding-3-small`, 1024 dimensions) and `ENGRAM_LLM_MODEL`
(default `openai/gpt-4o-mini`), through `OPENROUTER_BASE_URL`, with
Engram's provider routing block (`ENGRAM_PROVIDER_*`: zero-data-retention
endpoints only, no data collection, no fallbacks). A networked run refuses
to start unless that routing is in effect. Without `--allow-network`, the
harness also points the provider URL at an unreachable address.

Every model call is metered: number of calls, input and output tokens, and
estimated dollars, for embeddings and for pair classification, in total, per
memory and per 1k memories. Tokens come from the provider's `usage` field
when present, and are estimated (about 4 characters per token) otherwise.
The report says which (`token_source`). Dollars are always estimates from
`--price-embed`, `--price-llm-in` and `--price-llm-out` (USD per million
tokens; the defaults are assumed list prices, so check them).

`--max-spend-usd` is a hard cap on that estimate. Before each call the
harness checks whether it would pass the cap. If so, it stops, discards the
unfinished episode, and writes the results of the completed ones with
`stopped_early` set. A classifier that keeps failing also stops the run,
because the Dreamer would otherwise drop failed classifications silently.

`--dry-run-estimate` counts what a run would send: distinct texts to embed,
and an upper bound on pair classifications. Each memory is compared with up
to 45 of the memories written so far, as if every candidate passed the
Dreamer's similarity filter. Real classification counts are lower.

To plug in another embedder, give it `name`, `dims` (must equal
`ENGRAM_EMBEDDING_DIMENSIONS`) and
`async embed_with_usage(texts) -> (vectors, input_tokens or None)`; see
`benchmarks/embedders.py`.

## Metrics

Each turn of a conversation is stored as one memory (`"speaker: text"`,
split at 4000 characters). A question is scored against the ranked turns
its recall returns, de-duplicated:

- `turn_hit@k`: at least one evidence turn in the top k
- `turn_recall@k`: fraction of evidence turns in the top k
- `turn_all@k`: all evidence turns in the top k
- `session_hit@k`, `session_recall@k`: the same at session level

Questions without evidence (LongMemEval abstention questions) are counted
as skipped. Results are reported overall (`__all__`) and per category
(LongMemEval `question_type`, LoCoMo `category`).

## Results so far

LoCoMo, all 10 conversations (1,982 questions with evidence), BGE-M3
embeddings, no links (`--classifier none`). "Top 5": questions with an
evidence turn in the first 5 results.

| Run | Top 5 |
|---|---|
| `single_mode` (the default) | 50.2% |
| `full` (six axes) | 46.1% |
| `full` with reconsolidation on | 19.7% |
| `full` with attractor settling on | 20.4% |

Reconsolidation, on by default until this result, strengthened whatever a
recall returned, so later recalls kept returning the same memories. It is now
off by default. Attractor settling was already off by default. Embedding
modes in detail: [docs/embedding-modes.md](../docs/embedding-modes.md).

## Dataset formats

Formats as described by the datasets' public documentation. Fields not
listed are ignored.

### LongMemEval (`--dataset longmemeval`)

A JSON list; one object per question, each with its own haystack:

```json
{
  "question_id": "...",
  "question_type": "single-session-user",
  "question": "...",
  "answer": "...",
  "question_date": "2024/03/10 (Sun) 18:00",
  "haystack_session_ids": ["...", "..."],
  "haystack_dates": ["2024/02/01 (Thu) 09:15", "..."],
  "haystack_sessions": [[{"role": "user", "content": "...", "has_answer": true}, ...], ...],
  "answer_session_ids": ["..."]
}
```

Evidence: turns with `has_answer: true` and `answer_session_ids`. Question
ids ending in `_abs` are abstention questions. Each question is one episode
(one owner). The S, M and oracle files share this format; the benchmark
targets S (about 115k tokens of history per question, 500 questions).

### LoCoMo (`--dataset locomo`)

A JSON list of conversations:

```json
{
  "sample_id": "...",
  "conversation": {
    "speaker_a": "...", "speaker_b": "...",
    "session_1_date_time": "10:00 am on 3 January, 2024",
    "session_1": [{"speaker": "...", "dia_id": "D1:1", "text": "...",
                   "img_url": "...", "blip_caption": "..."}],
    "session_2_date_time": "...", "session_2": [...]
  },
  "qa": [{"question": "...", "answer": "...", "evidence": ["D1:3"], "category": 2}]
}
```

Evidence: the `dia_id`s in `evidence`. Category 5 questions are adversarial
(`adversarial_answer` instead of `answer`); they still have evidence and are
scored. Each conversation is one episode, with its questions asked in order.
Image captions are appended to the turn text.

## Caveats

- **Edges come from the Dreamer's LLM classification.** Without links,
  spreading activation and edge strengthening have nothing to act on, so
  `no_spreading` equals `full/nolinks` by construction. With links there is
  one LLM call per candidate pair (up to 45 per new memory): run
  `--dry-run-estimate` first, and start with LoCoMo or `--limit-episodes`.
- **Reconsolidation changes later recalls, not the current one.** LongMemEval
  asks one question per haystack, so `no_reconsolidation` equals `full/links`
  there by construction.
  LoCoMo asks many questions per conversation, so it shows the effect, which
  then depends on question order.
- **Decay is simulated.** Turn times are mapped onto the past relative to the
  question time, then the decay passes run. In production, decay follows
  wall-clock time, so this is an approximation. Edge decay only touches
  edges not updated for 30 days.
- **Ranks beyond about 10 are weak.** Engram seeds spreading with its top 10
  candidates; other candidates score only through spreading, otherwise 0,
  and ties are in no particular order. Prefer k at most 10.
- **Approximate search.** HNSW search filters by owner after the index scan.
  The harness raises `hnsw.ef_search` (default 1000) and keeps at most two
  owners in the table at a time, so that filtering doesn't starve results.
- The fake embedder and classifier exist only to exercise the pipeline;
  their numbers say nothing about retrieval quality.
