"""Metering of model calls: counts, tokens, estimated spend, and a hard cap.

Token counts come from provider responses when they report usage; otherwise
they are estimated (about 4 characters per token). Every figure records
which. Dollar amounts are always estimates from the configured prices.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

# USD per million tokens. Assumed list prices for Engram's default models
# (openai/text-embedding-3-small, openai/gpt-4o-mini); check the provider's
# current prices and override with --price-* before trusting the dollars.
DEFAULT_PRICES = {
    "embed_per_mtok": 0.02,
    "llm_in_per_mtok": 0.15,
    "llm_out_per_mtok": 0.60,
}

# Assumed completion size of one pair classification (JSON with six arrays).
EST_CLASSIFY_OUTPUT_TOKENS = 60


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


class SpendCapReached(RuntimeError):  # noqa: N818
    """The next call would take estimated spend past --max-spend-usd."""


@dataclass
class Bucket:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    calls_with_provider_usage: int = 0
    calls_with_estimated_usage: int = 0

    def token_source(self) -> str:
        if not self.calls:
            return "none"
        if not self.calls_with_estimated_usage:
            return "provider"
        if not self.calls_with_provider_usage:
            return "estimated"
        return "mixed"


@dataclass
class Meter:
    prices: dict = field(default_factory=lambda: dict(DEFAULT_PRICES))
    cap_usd: float | None = None
    embeddings: Bucket = field(default_factory=Bucket)
    classification: Bucket = field(default_factory=Bucket)

    def cost(self, kind: str, input_tokens: int, output_tokens: int = 0) -> float:
        if kind == "embeddings":
            return input_tokens * self.prices["embed_per_mtok"] / 1e6
        return (input_tokens * self.prices["llm_in_per_mtok"]
                + output_tokens * self.prices["llm_out_per_mtok"]) / 1e6

    @property
    def total_usd(self) -> float:
        return self.embeddings.usd + self.classification.usd

    # Set once the cap is reached; every later check fails too. Callers that
    # swallow exceptions (the Dreamer drops failed classifications) can't
    # hide it: the harness checks this after each step.
    stopped: str | None = None
    # Failed classification calls (the Dreamer would otherwise drop them
    # silently). Too many failures stop the run.
    classification_errors: int = 0
    last_error: str | None = None

    def classification_failed(self, exc: BaseException) -> None:
        self.classification_errors += 1
        self.last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
        ok = self.classification.calls
        if self.classification_errors >= 5 and self.classification_errors > ok:
            self.stopped = f"classifier keeps failing ({self.last_error})"

    def check(self, kind: str, est_input: int, est_output: int = 0) -> None:
        """Raise before a call whose estimated cost would pass the cap."""
        if self.stopped:
            raise SpendCapReached(self.stopped)
        if self.cap_usd is None:
            return
        if self.total_usd + self.cost(kind, est_input, est_output) > self.cap_usd:
            self.stopped = (
                f"next {kind} call would pass the cap of ${self.cap_usd:.4f} "
                f"(spent about ${self.total_usd:.4f})"
            )
            raise SpendCapReached(self.stopped)

    def raise_if_stopped(self) -> None:
        if self.stopped:
            raise SpendCapReached(self.stopped)

    def record(self, kind: str, input_tokens: int, output_tokens: int, *, from_provider: bool) -> None:
        b: Bucket = getattr(self, kind)
        b.calls += 1
        b.input_tokens += input_tokens
        b.output_tokens += output_tokens
        b.usd += self.cost(kind, input_tokens, output_tokens)
        if from_provider:
            b.calls_with_provider_usage += 1
        else:
            b.calls_with_estimated_usage += 1

    def report(self, memories: int) -> dict:
        out: dict = {"prices_usd_per_mtok": self.prices, "cap_usd": self.cap_usd,
                     "memories": memories, "total_usd": round(self.total_usd, 6),
                     "classification_errors": self.classification_errors,
                     "last_classification_error": self.last_error}
        for kind in ("embeddings", "classification"):
            b: Bucket = getattr(self, kind)
            d = asdict(b)
            d["usd"] = round(b.usd, 6)
            d["token_source"] = b.token_source()
            if memories:
                d["per_memory"] = {
                    "calls": round(b.calls / memories, 4),
                    "input_tokens": round(b.input_tokens / memories, 2),
                    "output_tokens": round(b.output_tokens / memories, 2),
                    "usd": round(b.usd / memories, 8),
                }
                d["per_1k_memories"] = {
                    k: round(v * 1000, 4) for k, v in d["per_memory"].items()
                }
            out[kind] = d
        return out
