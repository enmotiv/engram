"""Application configuration via environment variables."""

from typing import Literal
from urllib.parse import urlparse

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

    openrouter_api_key: str
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    engram_embedding_model: str = "openai/text-embedding-3-small"
    engram_embedding_dimensions: int = 1024
    engram_llm_model: str = "openai/gpt-4o-mini"

    # Provider routing on OpenRouter. By default, prompts and embedding
    # inputs go only to zero-data-retention endpoints that do not collect
    # data, and a request fails rather than falling back to another endpoint.
    # Sent only when openrouter_base_url points at OpenRouter.
    engram_provider_zdr: bool = True
    engram_provider_data_collection: str = "deny"
    engram_provider_allow_fallbacks: bool = False
    database_url: str
    redis_url: str = "redis://localhost:6379/0"
    engram_api_port: int = 8000
    engram_log_level: str = "INFO"
    engram_extensions: str = ""
    engram_retrieval_exclude_tags: str = ""
    engram_admin_secret: str = ""

    # Rate limit defaults for newly-provisioned API keys.
    # Sliding window is 60 seconds; these are requests-per-minute.
    # Service-to-service workloads (sweeps, backfills) can easily
    # exceed the old defaults (50 writes / 100 reads) under burst load.
    engram_default_rate_limit_writes: int = 300
    engram_default_rate_limit_reads: int = 600

    # Feature flags — all off by default. Enable per-mechanism via env vars.
    engram_flag_context_retrieval: bool = False    # Phase 1: context-scaffolded retrieval
    engram_flag_forgetting: bool = False           # Phase 2: retrieval-induced forgetting
    engram_flag_attractor: bool = False            # Phase 3: attractor dynamics
    engram_flag_metaplasticity: bool = False       # Phase 4: metaplasticity
    engram_flag_stdp: bool = False                 # Phase 5: spike-timing-dependent plasticity
    # Core mechanisms, on by default. Each can be switched off, e.g. for
    # ablation studies (benchmarks/).
    # Spreading activation: recall propagates activation over edges (2 hops).
    engram_flag_spreading_activation: bool = True
    # Weekly decay of stale edge weights and monthly pruning of weak edges.
    engram_flag_edge_decay: bool = True

    # Reconsolidation on recall (boost returned memories, strengthen their
    # co-retrieval edges). Off by default: recall is read-only. In the
    # retrieval benchmark (benchmarks/README.md) it cut evidence in the top 5
    # from 46.1% to 19.7%, because recall strengthened whatever it had just
    # returned. Set true to turn it on.
    engram_flag_reconsolidation: bool = False

    # How memories and cues are embedded.
    #   single:   one embedding of the text, stored in vec_semantic. The
    #             default: in the retrieval benchmark it found evidence in the
    #             top 5 for 50.2% of questions (six axes: 46.1%) and 56.4% of
    #             evidence turns in the top 10 (six axes: 48.8%), at a sixth
    #             of the vector storage (docs/embedding-modes.md).
    #   six_axis: six prefixed embeddings, one per axis, and recall that
    #             needs a match on at least two axes.
    # A deployment uses one mode for all its memories: switching an existing
    # deployment means re-embedding its memories (see docs/embedding-modes.md).
    engram_embedding_mode: Literal["single", "six_axis"] = "single"

    # How vector search keeps going when the owner/deleted filter removes
    # rows the index returned (pgvector >= 0.8.0). Without it, the index
    # returns its nearest ef_search rows across all owners and the filter
    # runs afterwards, so a cue that lands near another owner's memories can
    # come back empty. One of: relaxed_order, strict_order, off.
    engram_vector_iterative_scan: str = "relaxed_order"

    @property
    def provider_preferences(self) -> dict | None:
        """OpenRouter `provider` block, or None for other OpenAI-compatible APIs."""
        host = urlparse(self.openrouter_base_url).hostname or ""
        if not host.endswith("openrouter.ai"):
            return None
        return {
            "zdr": self.engram_provider_zdr,
            "data_collection": self.engram_provider_data_collection,
            "allow_fallbacks": self.engram_provider_allow_fallbacks,
        }

    @property
    def exclude_tags_set(self) -> set[str]:
        if not self.engram_retrieval_exclude_tags:
            return set()
        return {t.strip() for t in self.engram_retrieval_exclude_tags.split(",")}


settings = Settings()
