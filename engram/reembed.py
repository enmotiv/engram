"""Re-embed one owner's semantic axis, to switch embedding modes.

Single mode searches only vec_semantic, holding one embedding of the content
with no axis prefix. Six axis mode keeps a prefixed embedding there. This
rewrites vec_semantic for one owner's live memories to the target mode and
touches nothing else: the other five axes stay, so switching back only needs
this run again with --to six_axis.

    python -m engram.reembed --owner <uuid> --to single --dry-run
    python -m engram.reembed --owner <uuid> --to single

Run it before flipping ENGRAM_EMBEDDING_MODE. While it runs, recall still
works; one axis briefly mixes old and new vectors. Logs carry counts only.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from uuid import UUID

from engram.config import settings
from engram.core.db import close_pool, get_pool, tenant_connection
from engram.models import DIMENSION_PREFIXES
from engram.services.embedding import _embed_inputs

_SELECT = (
    "SELECT id, content FROM memory_nodes"
    " WHERE owner_id = $1 AND NOT is_deleted AND id > $2"
    " ORDER BY id"
)
_UPDATE = "UPDATE memory_nodes SET vec_semantic = $1 WHERE id = $2 AND owner_id = $3"
_NIL = UUID(int=0)


def embedding_input(content: str, to: str) -> str:
    """The text embedded for the target mode, exactly as the write path does."""
    return content if to == "single" else DIMENSION_PREFIXES["semantic"] + content


def estimate(rows: list, to: str, batch: int) -> dict:
    chars = sum(len(embedding_input(c, to)) for _, c in rows)
    return {
        "memories": len(rows),
        "characters": chars,
        "estimated_tokens": round(chars / 4),
        "api_calls": -(-len(rows) // batch),
    }


async def run(owner: UUID, to: str, batch: int, pause: float, dry_run: bool, after: UUID) -> int:
    pool = await get_pool(settings.database_url)
    done = 0
    try:
        async with tenant_connection(pool, owner) as conn:
            rows = [(r["id"], r["content"]) for r in await conn.fetch(_SELECT, owner, after)]
            print(f"reembed owner={str(owner)[:8]} to={to} " + " ".join(
                f"{k}={v}" for k, v in estimate(rows, to, batch).items()))
            if dry_run:
                return 0
            for i in range(0, len(rows), batch):
                chunk = rows[i:i + batch]
                vectors = await _embed_inputs([embedding_input(c, to) for _, c in chunk])
                async with conn.transaction():
                    await conn.execute("SET LOCAL lock_timeout = '5s'")
                    await conn.executemany(
                        _UPDATE, [(v, node_id, owner) for (node_id, _), v in zip(chunk, vectors, strict=True)]
                    )
                done += len(chunk)
                print(f"reembed progress={done}/{len(rows)} last_id={chunk[-1][0]}", flush=True)
                await asyncio.sleep(pause)
    finally:
        await close_pool(pool)
    print(f"reembed done={done}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--owner", type=UUID, required=True)
    ap.add_argument("--to", choices=("single", "six_axis"), required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--pause", type=float, default=0.5, help="seconds between batches")
    ap.add_argument("--after", type=UUID, default=_NIL, help="resume after this memory id")
    ap.add_argument("--dry-run", action="store_true", help="count only: no API calls, no writes")
    a = ap.parse_args(argv)
    return asyncio.run(run(a.owner, a.to, a.batch, a.pause, a.dry_run, a.after))


if __name__ == "__main__":
    sys.exit(main())
