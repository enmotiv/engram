# Embedding modes

Engram can embed each memory in one of two ways. The mode is set per
deployment with `ENGRAM_EMBEDDING_MODE`.

| Mode | Stores | Recall |
|---|---|---|
| `single` (default) | one embedding of the text, in `vec_semantic` | similarity on that vector, then spreading activation over edges |
| `six_axis` | six embeddings, one per axis (temporal, emotional, semantic, sensory, action, procedural), each made with an axis-specific prefix | search on all six; a memory needs a match of at least 0.3 on two or more axes; ranked by convergence across axes |

Everything else is the same in both modes: filters, type exclusions, typed
recall, spreading activation, the Dreamer's link classification, and
confidence levels. In single mode confidence comes from the top result's
similarity: high from 0.75, medium from 0.5. These thresholds are
provisional, carried over from six-axis mode, and will be calibrated against
confirm/reject judgments of recalls.

## Why single is the default

On the LoCoMo retrieval benchmark (10 conversations, 1,982 questions with
evidence; reconsolidation off; harness and method in `benchmarks/`). "Top 5":
questions with at least one evidence turn among the first 5 results. "Top
10": share of all evidence turns among the first 10.

| | Top 5 | Top 10 |
|---|---|---|
| Single mode (Engram, one embedding) | 50.2% | 56.4% |
| Plain cosine on one embedding, no Engram scoring | 46.7% | 52.8% |
| Six axes | 46.1% | 48.8% |
| Six axes, ranked by the axis matching the question type | 42.4% | 47.0% |
| Six axes, that axis weighted ×3 | 46.1% | 48.5% |

Question by question in the top 5, single mode did better than six axes on
165 questions and worse on 83.

By LoCoMo category (top 5 / top 10):

| | Single mode | Six axes |
|---|---|---|
| Single-hop | 58.5 / 68.1 | 53.9 / 61.1 |
| Multi-hop | 40.8 / 31.8 | 36.5 / 25.9 |
| Temporal | 63.2 / 71.8 | 66.4 / 67.2 |
| Open-domain | 31.5 / 30.6 | 25.0 / 28.5 |
| Adversarial | 35.0 / 44.3 | 27.1 / 30.9 |

Six axes ranked time evidence higher in the top 5, but single mode found
more of it in the top 10.

Six axes cost six embedding inputs per memory and per cue, six vector
columns and six vector indexes. They remain available for anyone who wants to
test kind-specific retrieval (for example, a felt-quality cue against the
emotional axis), which factual-recall benchmarks don't measure.

## Choosing a mode

Pick the mode before writing memories, and keep it. The two modes store
different vectors:

- A `six_axis` deployment reading memories written in `single` mode finds
  only one axis per memory, which is below its two-axis minimum, so those
  memories never surface.
- A `single` deployment reading memories written in `six_axis` mode compares
  a plain cue with the prefixed semantic-axis vector. It works, but less
  well than either mode on its own data.

Existing deployments that were running before this setting existed hold
six-axis data. To keep their behaviour, set `ENGRAM_EMBEDDING_MODE=six_axis`
before upgrading.

## Switching an existing deployment

Engram has no in-place re-embedding command yet. To switch modes:

1. Stop writes (and the Dreamer).
2. Set the new mode.
3. Re-embed every live memory with the new mode and update its vector
   columns: in `single` mode write the one embedding to `vec_semantic` and set
   the other five to NULL; in `six_axis` mode fill all six. Content, metadata,
   edges, activation and timestamps stay as they are.
4. Restart writes and the Dreamer.

Re-embedding calls the embedding model once per memory in single mode, and
with six inputs per memory in six-axis mode.

Migration 008 allows the five non-semantic columns to be empty. It changes
the catalog only and does not rewrite the table.
