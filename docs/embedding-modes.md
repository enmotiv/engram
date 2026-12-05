# Embedding modes

Engram can embed each memory in one of two ways. The mode is set per
deployment with `ENGRAM_EMBEDDING_MODE`.

| Mode | Stores | Recall |
|---|---|---|
| `single` (default) | one embedding of the text, in `vec_semantic` | similarity on that vector, then spreading activation over edges |
| `six_axis` | six embeddings, one per axis (temporal, emotional, semantic, sensory, action, procedural), each made with an axis-specific prefix | search on all six; a memory needs a match of at least 0.3 on two or more axes; ranked by convergence across axes |

Everything else is the same in both modes: filters, type exclusions, typed
recall, spreading activation, the Dreamer's link classification, and
confidence levels (in single mode, from the top result's similarity: high
from 0.75, medium from 0.5).

## Why single is the default

On the LoCoMo retrieval benchmark (10 conversations, about 2,000 questions,
reconsolidation off; see `benchmarks/README.md`), with the evidence turn
counted as found if it is among the results:

| | Top 5 | Top 10 |
|---|---|---|
| One embedding | 46.7% | 52.8% |
| Six axes | 46.1% | 48.8% |
| Six axes, searching only the axis matching the question type | 42.4% | 47.0% |
| Six axes, that axis weighted ×3 | 46.1% | 48.5% |

By question type, six axes did better in the top 5 on temporal questions
(66.4% vs 58.9%) but tied in the top 10 (67.2% each): they ranked time
evidence higher without finding anything one embedding missed. One embedding
led on single-hop, multi-hop, open-domain and adversarial questions.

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
