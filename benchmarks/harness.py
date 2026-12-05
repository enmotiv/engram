"""Ablation benchmark: retrieval quality of Engram configurations.

Ingests each episode of a dataset into fresh owners, asks its questions as
recall cues, and scores whether the evidence turns come back in the top k.
Answer generation is out of scope.

Configurations (see CONFIGS); every ablation is relative to `full`:
  full                the default deployment: every flag at its config.py default
  all_on              every mechanism flag on
  no_spreading        full with spreading activation off
  no_reconsolidation  full with reconsolidation (update-on-read) off
  no_edge_decay       full with edge decay and pruning off
  single_vector       one plain embedding per memory, cosine top-k, nothing else
  cue_axis            each question searches only the axis its cue type routes to
  cue_weighted        full, with the routed axis weighted up in convergence

Link classification (the Dreamer's LLM step that creates edges) is a second
axis: full and all_on run both with links (`/links`) and without (`/nolinks`);
the ablations run with links. Every Engram run starts from a copy of the
same ingested owner.

Offline smoke test (synthetic fixtures, fake embedder, fake classifier):

    python -m benchmarks.harness --smoke --dsn postgresql://...

Cost estimate for a planned run, with no database and no network:

    python -m benchmarks.harness --dataset locomo --data FILE \\
        --embedder provider --classifier provider --dry-run-estimate

Point --dsn only at a throwaway database: the harness applies migrations and
creates and deletes owners in it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from benchmarks.cost import (
    DEFAULT_PRICES,
    EST_CLASSIFY_OUTPUT_TOKENS,
    Meter,
    SpendCapReached,
    estimate_tokens,
)
from benchmarks.datasets import LOADERS, SYNTHETIC, Episode, Turn
from benchmarks.embedders import (
    CachedEmbedder,
    FakeClassifier,
    FakeEmbedder,
    MeteredClassifier,
    MeteredEmbedder,
    cached_classifier,
)
from benchmarks.scoring import aggregate, rank_units, score_question

_BOTH = ("links", "nolinks")
CONFIGS: dict[str, dict] = {
    "full": {"kind": "engram", "flags": {}, "links": _BOTH},
    "all_on": {"kind": "engram", "flags": "all", "links": _BOTH},
    "no_spreading": {"kind": "engram", "links": ("links",),
                     "flags": {"engram_flag_spreading_activation": False}},
    "no_reconsolidation": {"kind": "engram", "links": ("links",),
                           "flags": {"engram_flag_reconsolidation": False}},
    "no_edge_decay": {"kind": "engram", "links": ("links",),
                      "flags": {"engram_flag_edge_decay": False}},
    "single_vector": {"kind": "single_vector"},
    # Engram's single embedding mode (the default): written and recalled
    # through Engram with one plain vector per memory, no links.
    "single_mode": {"kind": "engram_single", "flags": {}},
    # Cue routing: a keyword rule (cue_axis_for) picks one axis per question.
    "cue_axis": {"kind": "engram", "links": ("nolinks",), "flags": {}, "ask": "axis"},
    "cue_weighted": {"kind": "engram", "links": ("nolinks",), "ask": "weighted",
                     "flags": {"engram_flag_context_retrieval": True}},
}

# Weight of the routed axis in cue_weighted; every other axis keeps 1.0.
CUE_AXIS_WEIGHT = 3.0

# Keyword rules, first match wins; anything else routes to semantic.
_CUE_RULES: list[tuple[str, re.Pattern]] = [
    ("emotional", re.compile(
        r"\b(feel|feels|felt|feeling|emotion\w*|happy|sad|upset|excited|proud|afraid|scared"
        r"|worried|nervous|love[sd]?|hate[sd]?|angry|frustrat\w*|grateful|enjoy\w*|mood)\b", re.I)),
    ("temporal", re.compile(
        r"\b(when|what (year|month|day|date|time)|how long|how often|before|after|since|ago"
        r"|first time|last (time|week|month|year))\b", re.I)),
    ("procedural", re.compile(
        r"\b(how (do|does|did|to|can|could)\b(?!.*\b(feel|felt)\b)|steps?|process|routine|habits?"
        r"|usually|method|technique)\b", re.I)),
    ("sensory", re.compile(
        r"\b(name[sd]?|how many|how much|number|what kind|which|colou?r|title|where)\b", re.I)),
    ("action", re.compile(
        r"\b(do|does|did|doing|plan\w*|decide[sd]?|start\w*|buy|bought|make|made|go|went"
        r"|join\w*|participat\w*)\b", re.I)),
]


def cue_axis_for(text: str) -> str:
    """The axis a question's cue type routes to."""
    for axis, pattern in _CUE_RULES:
        if pattern.search(text):
            return axis
    return "semantic"

# The string Engram embeds as its salience anchor
# (engram.services.embedding.get_salience_anchor). Kept identical so that
# salience is computed the same way with an injected embedder.
_SALIENCE_ANCHOR_TEXT = "This is extremely urgent, critical, and emotionally significant."
_MAX_CONTENT = 4000  # memory_nodes.content is capped at 4096 characters
_MAX_CANDIDATES = 45  # Dreamer: 15 semantic + 5 per axis x 6, de-duplicated


def flag_defaults() -> dict[str, bool]:
    """Every engram_flag_* at its config.py default (ignores env and .env)."""
    from engram.config import Settings

    return {k: f.default for k, f in Settings.model_fields.items() if k.startswith("engram_flag_")}


def config_flags(name: str, overrides: dict[str, bool]) -> dict[str, bool]:
    flags = {**flag_defaults(), **overrides}
    cfg = CONFIGS[name]["flags"]
    if cfg == "all":
        # --flag overrides still apply, e.g. all_on with reconsolidation off.
        return {**dict.fromkeys(flags, True), **overrides}
    return {**flags, **cfg}


def plan_runs(configs: list[str], have_classifier: bool) -> list[tuple[str, str, str | None]]:
    """(run name, config, link variant) for each run."""
    runs = []
    for name in configs:
        cfg = CONFIGS[name]
        if cfg["kind"] in ("single_vector", "engram_single"):
            runs.append((name, name, None))
            continue
        variants = [v for v in cfg["links"] if v == "nolinks" or have_classifier] or ["nolinks"]
        runs.extend((f"{name}/{v}", name, v) for v in variants)
    return runs


def memory_texts(turn: Turn) -> list[str]:
    text = f"{turn.speaker}: {turn.text}" if turn.speaker else turn.text
    text = text.strip()
    return [text[i:i + _MAX_CONTENT] for i in range(0, len(text), _MAX_CONTENT)]


# --- Embedding with an injected embedder ---------------------------------------


class Vectors:
    """Engram's six-axis encoding and a plain single-vector encoding."""

    def __init__(self, embedder) -> None:  # noqa: ANN001
        self.embedder = embedder
        self._anchor: list[float] | None = None

    async def six(self, text: str) -> dict[str, list[float]]:
        # Same as engram.services.embedding.embed_six_dimensions.
        from engram.models import AXES, DIMENSION_PREFIXES
        from engram.utilities.vectors import normalize_l2

        vecs = await self.embedder.embed([p + text for p in DIMENSION_PREFIXES.values()])
        return {axis: normalize_l2(list(v)) for axis, v in zip(AXES, vecs, strict=True)}

    async def plain(self, text: str) -> list[float]:
        from engram.utilities.vectors import normalize_l2

        return normalize_l2(list((await self.embedder.embed([text]))[0]))

    async def plain_as_six(self, text: str) -> dict[str, list[float]]:
        from engram.models import AXES

        v = await self.plain(text)
        return dict.fromkeys(AXES, v)

    async def salience(self, emotional: list[float]) -> float:
        # Same as engram.services.embedding.compute_salience.
        from engram.utilities.vectors import cosine_similarity, normalize_l2

        if self._anchor is None:
            self._anchor = normalize_l2(list((await self.embedder.embed([_SALIENCE_ANCHOR_TEXT]))[0]))
        return min(1.0, max(0.1, cosine_similarity(emotional, self._anchor)))


@contextmanager
def _patched(module, **attrs) -> Iterator[None]:  # noqa: ANN001, ANN003
    old = {k: getattr(module, k) for k in attrs}
    for k, v in attrs.items():
        setattr(module, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(module, k, v)


@contextmanager
def _flags(values: dict) -> Iterator[None]:
    from engram.config import settings

    old = {k: getattr(settings, k) for k in values}
    for k, v in values.items():
        setattr(settings, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(settings, k, v)


# --- Database helpers ------------------------------------------------------------


async def _new_owner(pool, label: str) -> uuid.UUID:  # noqa: ANN001
    from engram.repositories.owner_repo import create_owner

    oid = uuid.uuid4()
    async with pool.acquire() as conn:
        await create_owner(conn, oid, f"bench:{label}")
    return oid


async def _delete_owner(pool, owner: uuid.UUID) -> None:  # noqa: ANN001
    """Remove a benchmark owner and everything it holds."""
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("SELECT set_config('app.owner_id', $1, true)", str(owner))
        await conn.execute("DELETE FROM edges WHERE owner_id = $1", owner)
        await conn.execute("DELETE FROM memory_nodes WHERE owner_id = $1", owner)
        await conn.execute("DELETE FROM api_keys WHERE owner_id = $1", owner)
        await conn.execute("DELETE FROM owners WHERE id = $1", owner)


async def _ingest(pool, owner, turns: list[Turn], embed_fn, salience_fn, after_session=None,  # noqa: ANN001
                  *, single: bool = False) -> dict:
    """Write turns as memories through Engram's write path. Returns node -> turn keys.

    after_session(), if given, runs after each session's turns are written
    (the harness classifies links there, as a deployment's Dreamer would
    shortly after the writes). single: embed_fn stands in for Engram's
    single-mode embedding instead of the six-axis one.
    """
    from engram.models import SourceType
    from engram.services import write

    node_keys: dict[uuid.UUID, set[str]] = {}
    session_ids: dict[str, uuid.UUID] = {}

    async def _no_enqueue(_owner: str) -> None:
        return None  # the harness runs classification itself

    with _patched(
        write,
        **{"embed_single" if single else "embed_six_dimensions": embed_fn},
        compute_salience=salience_fn,
        _enqueue_classification=_no_enqueue,
    ):
        for i, t in enumerate(turns):
            sid = session_ids.setdefault(t.session, uuid.uuid5(uuid.NAMESPACE_URL, t.session))
            for chunk in memory_texts(t):
                r = await write.encode_memory(
                    pool, owner, chunk, SourceType.CONVERSATION, session_id=sid
                )
                nid = uuid.UUID(r.get("id") or r["existing_id"])
                node_keys.setdefault(nid, set()).add(t.key)
            last_of_session = i + 1 == len(turns) or turns[i + 1].session != t.session
            if after_session is not None and last_of_session:
                await after_session()
    return node_keys


async def _backdate(pool, owner, node_keys: dict, turns: list[Turn], now: datetime | None) -> int:  # noqa: ANN001
    """Set created_at/last_accessed so turn ages match the dataset's dates.

    Age is measured from the episode's question time; the result is placed
    that long before the real current time, because Engram's decay compares
    with NOW(). Nodes whose turns have no date keep their write time.
    """
    from engram.core.db import tenant_connection

    when = {t.key: t.when for t in turns if t.when}
    if not when:
        return 0
    ref = now or max(when.values())
    real_now = datetime.now(UTC)
    ids, times = [], []
    for nid, keys in node_keys.items():
        dated = [when[k] for k in keys if k in when]
        if dated:
            ids.append(nid)
            times.append(real_now - (ref - min(dated)))
    async with tenant_connection(pool, owner) as conn:
        await conn.execute(
            "UPDATE memory_nodes n SET created_at = v.t, last_accessed = v.t "
            "FROM unnest($2::uuid[], $3::timestamptz[]) AS v(id, t) "
            "WHERE n.id = v.id AND n.owner_id = $1",
            owner, ids, times,
        )
    return len(ids)


async def _backdate_edges(pool, owner) -> None:  # noqa: ANN001
    from engram.core.db import tenant_connection

    async with tenant_connection(pool, owner) as conn:
        await conn.execute(
            "UPDATE edges e SET created_at = GREATEST(a.created_at, b.created_at), "
            "updated_at = GREATEST(a.created_at, b.created_at) "
            "FROM memory_nodes a, memory_nodes b "
            "WHERE e.owner_id = $1 AND a.id = e.source_id AND b.id = e.target_id",
            owner,
        )


async def _clone(pool, src, dst, *, edges: bool) -> dict:  # noqa: ANN001
    """Copy src's nodes (and edges, if asked) to dst, with new ids.

    Row-level security lets a connection see one owner at a time, so the rows
    are read as src into temporary tables and written as dst.
    """
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("SELECT set_config('app.owner_id', $1, true)", str(src))
        await conn.execute(
            "CREATE TEMP TABLE clone_nodes ON COMMIT DROP AS "
            "SELECT * FROM memory_nodes WHERE owner_id = $1", src,
        )
        await conn.execute(
            "CREATE TEMP TABLE clone_edges ON COMMIT DROP AS "
            "SELECT * FROM edges WHERE owner_id = $1", src,
        )
        await conn.execute("SELECT set_config('app.owner_id', $1, true)", str(dst))

        async def _cols(table: str, skip: set[str]) -> list[str]:
            rows = await conn.fetch(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = $1 AND table_schema = current_schema() "
                "ORDER BY ordinal_position", table,
            )
            return [r["column_name"] for r in rows if r["column_name"] not in skip]

        old = [r["id"] for r in await conn.fetch("SELECT id FROM clone_nodes")]
        new = [uuid.uuid4() for _ in old]
        ncols = await _cols("memory_nodes", {"id", "owner_id"})
        await conn.execute(
            f"INSERT INTO memory_nodes (id, owner_id, {', '.join(ncols)}) "  # noqa: S608
            f"SELECT m.new_id, $1, {', '.join('n.' + c for c in ncols)} "
            "FROM clone_nodes n JOIN unnest($2::uuid[], $3::uuid[]) AS m(old_id, new_id) "
            "ON n.id = m.old_id",
            dst, old, new,
        )
        if edges:
            ecols = await _cols("edges", {"id", "owner_id", "source_id", "target_id"})
            await conn.execute(
                f"INSERT INTO edges (id, owner_id, source_id, target_id, {', '.join(ecols)}) "  # noqa: S608
                f"SELECT gen_random_uuid(), $1, ms.new_id, mt.new_id, "
                f"{', '.join('e.' + c for c in ecols)} FROM clone_edges e "
                "JOIN unnest($2::uuid[], $3::uuid[]) AS ms(old_id, new_id) ON e.source_id = ms.old_id "
                "JOIN unnest($2::uuid[], $3::uuid[]) AS mt(old_id, new_id) ON e.target_id = mt.old_id",
                dst, old, new,
            )
    return dict(zip(old, new, strict=True))


# --- Running one episode -----------------------------------------------------------


async def _ask_engram(pool, owner, vectors: Vectors, text: str, k: int, settle: bool) -> list:  # noqa: ANN001
    from engram.services.read import recall_memories

    cue = await vectors.six(text)
    res = await recall_memories(pool, owner, text, top_k=k, cue_vectors=cue, settle=settle)
    return [uuid.UUID(m.id) for m in res.memories]


async def _ask_cue_axis(pool, owner, vectors: Vectors, text: str, k: int, settle: bool) -> list:  # noqa: ANN001, ARG001
    """Rank by the routed axis alone (cosine top-k on that axis's vectors)."""
    from engram.core.db import tenant_connection
    from engram.repositories import memory_repo

    axis = cue_axis_for(text)
    cue = await vectors.six(text)
    async with tenant_connection(pool, owner) as conn:
        rows = await memory_repo.find_by_vector_similarity(conn, owner, cue[axis], axis, limit=k)
    return [r["id"] for r in rows]


async def _ask_cue_weighted(pool, owner, vectors: Vectors, text: str, k: int, settle: bool) -> list:  # noqa: ANN001
    from engram.services.read import recall_memories

    cue = await vectors.six(text)
    res = await recall_memories(
        pool, owner, text, top_k=k, cue_vectors=cue, settle=settle,
        axis_weights={cue_axis_for(text): CUE_AXIS_WEIGHT},
    )
    return [uuid.UUID(m.id) for m in res.memories]


async def _ask_engram_single(pool, owner, vectors: Vectors, text: str, k: int, settle: bool) -> list:  # noqa: ANN001
    from engram.services.read import recall_memories

    cue = {"semantic": await vectors.plain(text)}
    res = await recall_memories(pool, owner, text, top_k=k, cue_vectors=cue, settle=settle)
    return [uuid.UUID(m.id) for m in res.memories]


async def _ask_single_vector(pool, owner, vectors: Vectors, text: str, k: int, settle: bool) -> list:  # noqa: ANN001, ARG001
    from engram.core.db import tenant_connection
    from engram.repositories import memory_repo

    vec = await vectors.plain(text)
    async with tenant_connection(pool, owner) as conn:
        rows = await memory_repo.find_by_vector_similarity(conn, owner, vec, "semantic", limit=k)
    return [r["id"] for r in rows]


async def run_episode(pool, ep: Episode, args, vectors: Vectors, classifier, runs, meter) -> tuple[dict, dict]:  # noqa: ANN001
    """Run every planned run on one episode. Returns (per-run results, episode info)."""
    from engram.services import dreamer

    ks = args.k
    k_max = max(ks)
    turn_session = {t.key: t.session for t in ep.turns}
    questions = ep.questions[: args.limit_questions] if args.limit_questions else ep.questions
    out = {r: {"rows": [], "skipped": 0, "questions": []} for r, _, _ in runs}
    info: dict = {"eid": ep.eid, "nodes": 0, "edges_created": 0}
    owners: list[uuid.UUID] = []

    async def _questions(run: str, ask, owner, node_keys, settle: bool) -> None:  # noqa: ANN001
        for q in questions:
            got = await ask(pool, owner, vectors, q.text, k_max, settle)
            turns, sessions = rank_units(got, node_keys, turn_session)
            m = score_question(q, turns, sessions, ks)
            if m is None:
                out[run]["skipped"] += 1
                continue
            out[run]["rows"].append((q.category, m))
            if args.per_question:
                out[run]["questions"].append({"qid": q.qid, "retrieved_turns": turns[:k_max], **m})

    try:
        for run, name, _ in runs:
            if CONFIGS[name]["kind"] != "single_vector":
                continue
            owner = await _new_owner(pool, f"{ep.eid}:single-vector")
            owners.append(owner)
            with _flags({"engram_embedding_mode": "six_axis"}):
                keys = await _ingest(pool, owner, ep.turns, vectors.plain_as_six, _const_salience)
            info["nodes"] = info["nodes"] or len(keys)
            await _questions(run, _ask_single_vector, owner, keys, False)
            await _delete_owner(pool, owner)
            owners.remove(owner)

        for run, name, _ in runs:
            if CONFIGS[name]["kind"] != "engram_single":
                continue
            owner = await _new_owner(pool, f"{ep.eid}:{run}")
            owners.append(owner)
            flags = {**config_flags(name, args.flag_overrides), "engram_embedding_mode": "single"}
            with _flags(flags):
                async def _plain(text: str) -> dict:
                    return {"semantic": await vectors.plain(text)}

                keys = await _ingest(pool, owner, ep.turns, _plain, vectors.salience, single=True)
                info["nodes"] = info["nodes"] or len(keys)
                await _backdate(pool, owner, keys, ep.turns, ep.now)
                for _ in range(args.decay_cycles):
                    await dreamer.decay_activations(pool, owner)
                await _questions(run, _ask_engram_single, owner, keys, flags["engram_flag_attractor"])
            await _delete_owner(pool, owner)
            owners.remove(owner)

        engram_runs = [r for r in runs if r[2] is not None]
        if not engram_runs:
            return out, info
        # The other Engram configs measure six-axis mode.
        with _flags({"engram_embedding_mode": "six_axis"}):
            await _six_axis_runs(pool, ep, args, vectors, classifier, meter, engram_runs,
                                 owners, info, _questions)
    finally:
        if not args.keep:
            for o in owners:
                await _delete_owner(pool, o)
            owners.clear()
    return out, info


async def _six_axis_runs(pool, ep: Episode, args, vectors: Vectors, classifier, meter,  # noqa: ANN001
                         engram_runs, owners: list, info: dict, _questions) -> None:  # noqa: ANN001
    """One shared six-axis template per episode, cloned for each config."""
    from engram.services import dreamer

    template = await _new_owner(pool, f"{ep.eid}:template")
    owners.append(template)
    classify = None
    if any(v == "links" for _, _, v in engram_runs):
        async def classify() -> None:
            # Under default flags, as a default deployment would.
            with _flags({**flag_defaults(), **args.flag_overrides}), \
                    _patched(dreamer, llm_classify=classifier):
                stats = await dreamer.process_new_memories(pool, template)
            # The Dreamer drops classifications that raise; don't let a
            # spend-cap stop pass as "no edges".
            meter.raise_if_stopped()
            for k in ("memories_processed", "candidates_evaluated", "edges_created"):
                info[k] = info.get(k, 0) + stats.get(k, 0)

    keys = await _ingest(pool, template, ep.turns, vectors.six, vectors.salience, classify)
    info["nodes"] = len(keys)
    await _backdate(pool, template, keys, ep.turns, ep.now)
    if classify is not None:
        await _backdate_edges(pool, template)

    for run, name, variant in engram_runs:
        owner = await _new_owner(pool, f"{ep.eid}:{run}")
        owners.append(owner)
        mapping = await _clone(pool, template, owner, edges=variant == "links")
        ckeys = {mapping[n]: v for n, v in keys.items()}
        flags = config_flags(name, args.flag_overrides)
        with _flags(flags):
            # Background jobs, as they would have run over the history.
            # Each is a no-op when its flag is off.
            for _ in range(args.decay_cycles):
                await dreamer.decay_activations(pool, owner)
            await dreamer.decay_edge_weights(pool, owner)
            await dreamer.prune_edges(pool, owner)
            ask = {"engram": _ask_engram, "axis": _ask_cue_axis, "weighted": _ask_cue_weighted}[
                CONFIGS[name].get("ask", "engram")]
            await _questions(run, ask, owner, ckeys, flags["engram_flag_attractor"])
        await _delete_owner(pool, owner)
        owners.remove(owner)
    await _delete_owner(pool, template)
    owners.remove(template)


async def _const_salience(_v: list[float]) -> float:
    return 0.5


# --- Dry-run estimate ------------------------------------------------------------------


def estimate(datasets: list[tuple[str, list[Episode]]], args, runs) -> dict:  # noqa: ANN001
    """Calls, tokens and dollars a run would need, without DB or network.

    Assumes the run's embedding cache (each distinct text embedded once).
    Pair classification is an upper bound. Links are classified after each
    session, so each memory of a session is compared with up to 45 of the
    memories written so far (earlier sessions and its own), as if every
    candidate passed the Dreamer's similarity filter and no node hit its
    edge limit.
    """
    from engram.models import DIMENSION_PREFIXES
    from engram.services.dreamer import _CLASSIFICATION_PROMPT

    prefixes = list(DIMENSION_PREFIXES.values())
    any_engram = any(v is not None for _, _, v in runs)
    any_single = any(v is None for _, _, v in runs)
    any_links = any(v == "links" for _, _, v in runs)
    template_tokens = estimate_tokens(_CLASSIFICATION_PROMPT.format(new_content="", old_content=""))

    meter = Meter(prices=args.prices)
    seen_six: set[str] = set()
    seen_plain: set[str] = set()
    memories = 0
    per_dataset = {}

    def _emb(texts: list[str]) -> None:
        meter.embeddings.calls += 1
        n = sum(estimate_tokens(t) for t in texts)
        meter.embeddings.input_tokens += n
        meter.embeddings.usd += meter.cost("embeddings", n)
        meter.embeddings.calls_with_estimated_usage += 1

    if any_engram:
        _emb([_SALIENCE_ANCHOR_TEXT])
    for ds_name, episodes in datasets:
        ds_mem = 0
        ds_pairs = 0
        for ep in episodes:
            contents = list(dict.fromkeys(c for t in ep.turns for c in memory_texts(t)))
            ds_mem += len(contents)
            qs = ep.questions[: args.limit_questions] if args.limit_questions else ep.questions
            for text in contents + [q.text for q in qs]:
                if any_engram and text not in seen_six:
                    seen_six.add(text)
                    _emb([p + text for p in prefixes])
                if any_single and text not in seen_plain:
                    seen_plain.add(text)
                    _emb([text])
            if any_links and args.classifier != "none":
                seen: set[str] = set()
                written_tokens = 0
                sessions: dict[str, list[str]] = {}
                for t in ep.turns:
                    sessions.setdefault(t.session, []).extend(memory_texts(t))
                for texts in sessions.values():
                    batch = [c for c in dict.fromkeys(texts) if c not in seen]
                    seen.update(batch)
                    written_tokens += sum(estimate_tokens(c) for c in batch)
                    pool_size = len(seen)
                    avg = written_tokens / pool_size if pool_size else 0
                    for c in batch:
                        k = min(pool_size - 1, _MAX_CANDIDATES)
                        if k <= 0:
                            continue
                        n_in = round(k * (template_tokens + estimate_tokens(c) + avg))
                        n_out = k * EST_CLASSIFY_OUTPUT_TOKENS
                        b = meter.classification
                        b.calls += k
                        b.input_tokens += n_in
                        b.output_tokens += n_out
                        b.usd += meter.cost("classification", n_in, n_out)
                        b.calls_with_estimated_usage += k
                        ds_pairs += k
        memories += ds_mem
        per_dataset[ds_name] = {
            "episodes": len(episodes),
            "memories": ds_mem,
            "questions": sum(
                len(ep.questions[: args.limit_questions] if args.limit_questions else ep.questions)
                for ep in episodes
            ),
            "classification_calls_upper_bound": ds_pairs,
        }
    return {"datasets": per_dataset, "cost": meter.report(memories)}


# --- CLI -------------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=sorted(LOADERS), help="dataset format")
    p.add_argument("--data", help="local path to the dataset file")
    p.add_argument("--smoke", action="store_true",
                   help="run the built-in synthetic fixtures with the fake embedder and classifier")
    p.add_argument("--dsn", help="throwaway Postgres+pgvector database (not needed for --dry-run-estimate)")
    p.add_argument("--configs", default=",".join(CONFIGS), help="comma-separated, from: " + ", ".join(CONFIGS))
    p.add_argument("--k", default="1,3,5,10", help="cutoffs, comma-separated")
    p.add_argument("--embedder", choices=["fake", "provider"], default="fake",
                   help="fake: offline hashed bag of words. provider: Engram's configured "
                        "embedding API (network, paid)")
    p.add_argument("--classifier", choices=["none", "fake", "similarity", "provider"], default="none",
                   help="link classifier for the Dreamer step. none: no /links runs. similarity: "
                        "every candidate that passed the Dreamer's similarity filter becomes an "
                        "associative link (no model). provider: Engram's configured LLM (network, paid)")
    p.add_argument("--cache", default=":memory:",
                   help="sqlite file caching embeddings and classifications across runs "
                        "(default: in memory, this run only)")
    p.add_argument("--allow-network", action="store_true",
                   help="required for --embedder/--classifier provider")
    p.add_argument("--max-spend-usd", type=float,
                   help="hard cap on estimated spend; required with --allow-network. The run "
                        "stops before a call that would pass it and writes partial results")
    p.add_argument("--dry-run-estimate", action="store_true",
                   help="load the data and estimate calls, tokens and dollars; no DB, no network")
    p.add_argument("--price-embed", type=float, default=DEFAULT_PRICES["embed_per_mtok"],
                   help="USD per million embedding input tokens (default %(default)s, assumed)")
    p.add_argument("--price-llm-in", type=float, default=DEFAULT_PRICES["llm_in_per_mtok"],
                   help="USD per million classifier input tokens (default %(default)s, assumed)")
    p.add_argument("--price-llm-out", type=float, default=DEFAULT_PRICES["llm_out_per_mtok"],
                   help="USD per million classifier output tokens (default %(default)s, assumed)")
    p.add_argument("--decay-cycles", type=int, default=24,
                   help="activation-decay passes before questions (no-op unless that flag is on)")
    p.add_argument("--ef-search", type=int, default=1000, help="hnsw.ef_search for the session")
    p.add_argument("--flag", action="append", default=[],
                   help="override a flag default for every Engram run, e.g. engram_flag_stdp=true")
    p.add_argument("--limit-episodes", type=int, default=0)
    p.add_argument("--episode", type=int, default=None,
                   help="run only this episode (0-based), e.g. to run episodes in parallel processes")
    p.add_argument("--limit-questions", type=int, default=0, help="per episode")
    p.add_argument("--per-question", action="store_true", help="include per-question rows in --out")
    p.add_argument("--keep", action="store_true",
                   help="leave an episode's owners in place if it fails (debugging)")
    p.add_argument("--no-migrate", action="store_true")
    p.add_argument("--out", help="write results JSON here")
    args = p.parse_args(argv)
    if not args.smoke and not (args.dataset and args.data):
        p.error("give --dataset and --data, or --smoke")
    if not args.dry_run_estimate and not args.dsn:
        p.error("--dsn is required (except with --dry-run-estimate)")
    args.k = sorted({int(x) for x in args.k.split(",")})
    args.configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = set(args.configs) - set(CONFIGS)
    if unknown:
        p.error(f"unknown configs: {', '.join(sorted(unknown))}")
    args.flag_overrides = {}
    for f in args.flag:
        name, _, val = f.partition("=")
        args.flag_overrides[name.strip()] = val.strip().lower() in ("1", "true", "yes", "on")
    args.prices = {
        "embed_per_mtok": args.price_embed,
        "llm_in_per_mtok": args.price_llm_in,
        "llm_out_per_mtok": args.price_llm_out,
    }
    if args.smoke:
        args.classifier = "fake"
        args.embedder = "fake"
    networked = args.embedder == "provider" or args.classifier == "provider"
    if args.dry_run_estimate:
        if args.allow_network:
            p.error("--dry-run-estimate never uses the network; drop --allow-network")
    elif networked and not args.allow_network:
        p.error("--embedder/--classifier provider call a paid external API; add --allow-network")
    if args.allow_network and args.max_spend_usd is None:
        p.error("--max-spend-usd is required with --allow-network")
    return args


def _prepare_env(args: argparse.Namespace) -> None:
    """Must run before anything imports engram (settings load at import)."""
    args.configured_base_url = os.environ.get("OPENROUTER_BASE_URL")
    os.environ["DATABASE_URL"] = args.dsn or "postgresql://unused@127.0.0.1:9/unused"
    # A local .env may name another database for migrations; never use it.
    os.environ["ENGRAM_MIGRATION_DATABASE_URL"] = os.environ["DATABASE_URL"]
    if not args.allow_network:
        # Nothing should reach a provider; make sure nothing can.
        os.environ["OPENROUTER_API_KEY"] = "unused"
        os.environ["OPENROUTER_BASE_URL"] = "http://127.0.0.1:9/v1"
    os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:9/0")


def _routing(args: argparse.Namespace) -> dict:
    """Provider, models and routing a networked run uses (or would use)."""
    from engram.config import Settings, settings

    base = args.configured_base_url if not args.allow_network else settings.openrouter_base_url
    base = base or Settings.model_fields["openrouter_base_url"].default
    probe = settings.model_copy(update={"openrouter_base_url": base})
    return {
        "base_url": base,
        "provider_preferences": probe.provider_preferences,
        "embedding_model": settings.engram_embedding_model,
        "embedding_dimensions": settings.engram_embedding_dimensions,
        "classification_model": settings.engram_llm_model,
    }


def _require_zero_retention(routing: dict) -> None:
    prefs = routing["provider_preferences"]
    ok = bool(prefs) and prefs["zdr"] is True and prefs["data_collection"] == "deny" \
        and prefs["allow_fallbacks"] is False
    if not ok:
        raise SystemExit(
            "refusing a networked run: provider routing is not zero-data-retention "
            f"with no data collection and no fallbacks ({routing})"
        )


async def main(argv: list[str] | None = None) -> dict:
    args = _parse_args(argv)
    _prepare_env(args)

    import structlog

    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.ERROR))

    from engram.config import settings

    for name in args.flag_overrides:
        if not hasattr(settings, name):
            raise SystemExit(f"unknown flag: {name}")

    routing = _routing(args)
    if args.allow_network:
        _require_zero_retention(routing)

    if args.smoke:
        datasets = [(name, LOADERS[name](path)) for name, path in SYNTHETIC.items()]
    else:
        datasets = [(args.dataset, LOADERS[args.dataset](args.data))]
    if args.limit_episodes:
        datasets = [(n, eps[: args.limit_episodes]) for n, eps in datasets]
    if args.episode is not None:
        datasets = [(n, eps[args.episode: args.episode + 1]) for n, eps in datasets]

    runs = plan_runs(args.configs, args.classifier != "none")
    report: dict = {
        "mode": "dry-run-estimate" if args.dry_run_estimate else "run",
        "embedder": args.embedder,
        "classifier": args.classifier,
        "routing": routing,
        "runs": [r for r, _, _ in runs],
        "k": args.k,
        "flag_defaults": flag_defaults(),
        "flag_overrides": args.flag_overrides,
        "run_flags": {r: config_flags(n, args.flag_overrides) for r, n, v in runs if v is not None},
    }

    if args.dry_run_estimate:
        report.update(estimate(datasets, args, runs))
        _print_cost(report["cost"])
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=2, default=str))
        return report

    import asyncpg

    from engram.core.db import _init_connection
    from engram.migrations import runner

    if not args.no_migrate:
        await runner.run_migrations()

    meter = Meter(prices=args.prices, cap_usd=args.max_spend_usd)
    if args.embedder == "fake":
        inner = FakeEmbedder(settings.engram_embedding_dimensions)
    else:
        from benchmarks.embedders import ProviderEmbedder

        inner = ProviderEmbedder()
    embedder = CachedEmbedder(MeteredEmbedder(inner, meter), args.cache)
    report["embedder_name"] = inner.name

    classifier = None
    if args.classifier != "none":
        if args.classifier == "fake":
            cinner = FakeClassifier()
        elif args.classifier == "similarity":
            from benchmarks.embedders import SimilarityClassifier

            cinner = SimilarityClassifier()
        else:
            from benchmarks.embedders import ProviderClassifier

            cinner = ProviderClassifier()
        classifier = cached_classifier(MeteredClassifier(cinner, meter), args.cache)
        report["classifier_name"] = cinner.name

    pool = await asyncpg.create_pool(
        args.dsn, min_size=2, max_size=10, init=_init_connection,
        server_settings={"hnsw.ef_search": str(args.ef_search)},
    )
    vectors = Vectors(embedder)
    report["datasets"] = {}
    memories = 0
    stopped = None
    try:
        for ds_name, episodes in datasets:
            results = {r: {"rows": [], "skipped": 0, "questions": []} for r, _, _ in runs}
            infos: list[dict] = []
            t0 = time.monotonic()
            for i, ep in enumerate(episodes, 1):
                try:
                    out, info = await run_episode(pool, ep, args, vectors, classifier, runs, meter)
                except SpendCapReached as exc:
                    stopped = {"reason": str(exc), "dataset": ds_name, "at_episode": ep.eid,
                               "episodes_completed": i - 1}
                    break
                # Only complete episodes count, so partial results stay consistent.
                for r, v in out.items():
                    results[r]["rows"] += v["rows"]
                    results[r]["skipped"] += v["skipped"]
                    results[r]["questions"] += v["questions"]
                infos.append(info)
                memories += info["nodes"]
                print(f"[{ds_name}] episode {i}/{len(episodes)} {ep.eid}: {len(ep.turns)} turns, "
                      f"{len(ep.questions)} questions, ~${meter.total_usd:.4f} so far", file=sys.stderr)
            report["datasets"][ds_name] = {
                "episodes_completed": len(infos),
                "episodes": len(episodes),
                "seconds": round(time.monotonic() - t0, 1),
                "memories": sum(e["nodes"] for e in infos),
                "edges_created": sum(e.get("edges_created", 0) for e in infos),
                "runs": {
                    r: {
                        "scored": len(v["rows"]),
                        "skipped_no_evidence": v["skipped"],
                        "metrics": aggregate(v["rows"]),
                        **({"questions": v["questions"]} if args.per_question else {}),
                    }
                    for r, v in results.items()
                },
            }
            if stopped:
                break
    finally:
        await pool.close()
        report["stopped_early"] = stopped
        report["cost"] = meter.report(memories)
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=2, default=str))

    _print_table(report)
    _print_cost(report["cost"])
    if stopped:
        print(f"\nSTOPPED EARLY: {stopped['reason']}", file=sys.stderr)
    return report


def _print_table(report: dict) -> None:
    for ds, d in report["datasets"].items():
        print(f"\n{ds}: {d['episodes_completed']}/{d['episodes']} episodes, {d['memories']} memories, "
              f"{d['edges_created']} edges created, {d['seconds']}s")
        present = {m for c in d["runs"].values() for m in c["metrics"].get("__all__", {})}
        shown = [
            f"{m}@{k}" for m in ("turn_hit", "turn_recall", "session_hit")
            for k in report["k"] if f"{m}@{k}" in present
        ]
        if not shown:
            print("  (nothing scored)")
            continue
        print("  " + "run".ljust(28) + "n".rjust(5) + "".join(m.rjust(16) for m in shown))
        for name, c in d["runs"].items():
            allm = c["metrics"].get("__all__", {})
            cells = "".join(
                (f"{allm[m]:.3f}" if allm.get(m) is not None else "-").rjust(16) for m in shown
            )
            print("  " + name.ljust(28) + str(allm.get("n", 0)).rjust(5) + cells)


def _print_cost(cost: dict) -> None:
    print(f"\ncost (estimated $; prices per Mtok {cost['prices_usd_per_mtok']}), "
          f"{cost['memories']} memories, total ${cost['total_usd']:.4f}")
    for kind in ("embeddings", "classification"):
        b = cost[kind]
        per1k = b.get("per_1k_memories", {})
        print(f"  {kind:15s} calls {b['calls']:>10,}  in {b['input_tokens']:>14,}  "
              f"out {b['output_tokens']:>12,}  ${b['usd']:>10.4f}  tokens: {b['token_source']}"
              + (f"  | per 1k memories: {per1k.get('calls', 0):,.0f} calls, "
                 f"${per1k.get('usd', 0):.4f}" if per1k else ""))


if __name__ == "__main__":
    asyncio.run(main())
