"""Injectable embedders and edge classifiers for the benchmark.

An embedder has `name: str`, `dims: int` and
`async embed_with_usage(texts) -> (vectors, input_tokens or None)`.

A classifier has `name: str` and
`async classify_with_usage(prompt) -> (raw_text, (input, output) tokens or None)`,
where raw_text is what engram.services.embedding.llm_classify returns.

Metered* wrappers count calls, tokens and estimated spend, and enforce the
spend cap. Cached* wrappers sit outside them, so cache hits cost nothing.

The fake ones are deterministic and offline, for smoke tests only: their
numbers say nothing about real retrieval quality.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from array import array
from pathlib import Path

from benchmarks.cost import EST_CLASSIFY_OUTPUT_TOKENS, Meter, estimate_tokens

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


# --- Embedders -------------------------------------------------------------------


class FakeEmbedder:
    """Hashed bag of words: texts that share words get similar vectors."""

    real = False

    def __init__(self, dims: int) -> None:
        self.dims = dims
        self.name = f"fake-bow-{dims}"

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dims
        for tok in _tokens(text):
            h = hashlib.sha256(tok.encode()).digest()
            idx = int.from_bytes(h[:4], "big") % self.dims
            vec[idx] += 1.0 if h[4] & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [x / norm for x in vec]

    async def embed_with_usage(self, texts: list[str]) -> tuple[list[list[float]], int | None]:
        return [self._one(t) for t in texts], None

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return (await self.embed_with_usage(texts))[0]


class ProviderEmbedder:
    """The embedding API Engram is configured with (network, costs money).

    Same request as engram.services.embedding.embed_six_dimensions: model,
    dimensions, float encoding, and the provider routing block from
    settings (zero-data-retention by default). Reads usage from the response.
    """

    real = True

    def __init__(self) -> None:
        from engram.config import settings

        self.dims = settings.engram_embedding_dimensions
        self.model = settings.engram_embedding_model
        self.name = f"provider:{self.model}:{self.dims}"

    async def embed_with_usage(self, texts: list[str]) -> tuple[list[list[float]], int | None]:
        from engram.services.embedding import _provider_body, get_client

        resp = await get_client().embeddings.create(
            model=self.model,
            input=texts,
            dimensions=self.dims,
            encoding_format="float",
            extra_body=_provider_body(),
        )
        usage = getattr(resp, "usage", None)
        return [d.embedding for d in resp.data], (usage.prompt_tokens if usage else None)


class MeteredEmbedder:
    def __init__(self, inner, meter: Meter) -> None:  # noqa: ANN001
        self.inner, self.meter = inner, meter
        self.dims, self.name = inner.dims, inner.name

    async def embed(self, texts: list[str]) -> list[list[float]]:
        est = sum(estimate_tokens(t) for t in texts)
        self.meter.check("embeddings", est)
        vecs, used = await self.inner.embed_with_usage(texts)
        self.meter.record("embeddings", used if used is not None else est, 0,
                          from_provider=used is not None)
        return vecs


class CachedEmbedder:
    """Cache keyed by (embedder name, text): each distinct text is embedded once.

    path ':memory:' caches for one run; a file also covers later runs.
    """

    def __init__(self, inner, path: str | Path = ":memory:") -> None:  # noqa: ANN001
        self.inner = inner
        self.dims = inner.dims
        self.name = inner.name
        self._db = sqlite3.connect(str(path))
        self._db.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB)")

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.name}\0{text}".encode()).hexdigest()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        keys = [self._key(t) for t in texts]
        found: dict[str, list[float]] = {}
        for k in set(keys):
            row = self._db.execute("SELECT v FROM emb WHERE k = ?", (k,)).fetchone()
            if row:
                found[k] = array("f", row[0]).tolist()
        missing = [i for i, k in enumerate(keys) if k not in found]
        if missing:
            vecs = await self.inner.embed([texts[i] for i in missing])
            for i, v in zip(missing, vecs, strict=True):
                found[keys[i]] = list(v)
                self._db.execute(
                    "INSERT OR REPLACE INTO emb VALUES (?, ?)",
                    (keys[i], array("f", v).tobytes()),
                )
            self._db.commit()
        return [found[k] for k in keys]


# --- Edge classifiers (the Dreamer's LLM step) ---------------------------------------

_MEMORY = re.compile(r'MEMORY [AB] \((?:new|existing)\): "(.*?)"\n', re.S)
_AXES = ("temporal", "emotional", "semantic", "sensory", "action", "procedural")


class FakeClassifier:
    """Associative semantic edge when the two memories share enough words."""

    real = False
    name = "fake-overlap"

    async def classify_with_usage(self, prompt: str) -> tuple[str, tuple[int, int] | None]:
        found = _MEMORY.findall(prompt)
        out = {a: [] for a in _AXES}
        if len(found) == 2:
            a, b = ({t for t in _tokens(x) if len(t) > 3} for x in found)
            if len(a & b) / max(1, len(a | b)) >= 0.2:
                out["semantic"] = [{"type": "associative", "weight": 0.6}]
        return json.dumps(out), None


class SimilarityClassifier:
    """Links from embedding similarity alone: no model.

    The Dreamer sends a pair only when the candidate passed its vector
    similarity filter, so accepting every pair it sends makes one
    associative semantic edge per similar candidate. Zero tokens.
    """

    real = False
    name = "similarity"

    async def classify_with_usage(self, prompt: str) -> tuple[str, tuple[int, int] | None]:
        out = {a: [] for a in _AXES}
        out["semantic"] = [{"type": "associative", "weight": 0.6}]
        return json.dumps(out), (0, 0)


async def fake_classifier(prompt: str) -> str:
    return (await FakeClassifier().classify_with_usage(prompt))[0]


class ProviderClassifier:
    """The LLM Engram is configured with (network, costs money).

    Same request as engram.services.embedding.llm_classify: model,
    temperature 0, and the provider routing block. Reads usage.
    """

    real = True

    def __init__(self) -> None:
        from engram.config import settings

        self.model = settings.engram_llm_model
        self.name = f"provider:{self.model}"

    async def classify_with_usage(self, prompt: str) -> tuple[str, tuple[int, int] | None]:
        from engram.services.embedding import _provider_body, get_client

        resp = await get_client().chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            extra_body=_provider_body(),
        )
        usage = getattr(resp, "usage", None)
        text = resp.choices[0].message.content or ""
        return text, ((usage.prompt_tokens, usage.completion_tokens) if usage else None)


class MeteredClassifier:
    def __init__(self, inner, meter: Meter) -> None:  # noqa: ANN001
        self.inner, self.meter, self.name = inner, meter, inner.name

    async def __call__(self, prompt: str) -> str:
        est_in = estimate_tokens(prompt)
        self.meter.check("classification", est_in, EST_CLASSIFY_OUTPUT_TOKENS)
        try:
            text, used = await self.inner.classify_with_usage(prompt)
        except Exception as exc:
            self.meter.classification_failed(exc)
            raise
        if used is not None:
            self.meter.record("classification", used[0], used[1], from_provider=True)
        else:
            self.meter.record("classification", est_in, estimate_tokens(text), from_provider=False)
        return text


def cached_classifier(inner, path: str | Path = ":memory:"):  # noqa: ANN001, ANN201
    """Cache classifier answers by prompt; same pair, same answer, no new call."""
    db = sqlite3.connect(str(path))
    db.execute("CREATE TABLE IF NOT EXISTS cls (k TEXT PRIMARY KEY, v TEXT)")

    async def _classify(prompt: str) -> str:
        k = hashlib.sha256(f"{inner.name}\0{prompt}".encode()).hexdigest()
        row = db.execute("SELECT v FROM cls WHERE k = ?", (k,)).fetchone()
        if row:
            return row[0]
        out = await inner(prompt)
        db.execute("INSERT OR REPLACE INTO cls VALUES (?, ?)", (k, out))
        db.commit()
        return out

    return _classify
