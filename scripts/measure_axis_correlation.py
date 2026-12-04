"""Measure how separable Engram's six axis embeddings are in practice.

All six vectors are produced by one embedding model with different instruction
prefixes. If they are highly correlated, "matched on 2+ axes" is nearly
automatic whenever one axis matches, and convergence scoring behaves much like
single-vector similarity. Run this against a real database before making
claims about channel separation.

Read-only. Uses DATABASE_URL (or --dsn). Requires numpy.

    python scripts/measure_axis_correlation.py --owner <uuid> --sample 300

For a random sample of memory pairs it computes the cosine similarity on each
axis, then reports:
  1. the Pearson correlation between axes' similarity scores across pairs
     (near 1.0 = the axes rank pairs the same way, i.e. not separable);
  2. how often a pair that clears the recall threshold on one axis also clears
     it on a second axis (near 100% = the 2-axis rule adds little).
"""

import argparse
import asyncio
import os
import random

import asyncpg
import numpy as np

AXES = ["temporal", "emotional", "semantic", "sensory", "action", "procedural"]
THRESHOLD = 0.3  # matches recall's per-axis threshold


def _parse_vec(v) -> np.ndarray:
    if isinstance(v, str):
        return np.array([float(x) for x in v.strip("[]").split(",")], dtype=np.float32)
    return np.asarray(v, dtype=np.float32)


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dsn", default=os.environ.get("DATABASE_URL"))
    ap.add_argument("--owner", help="limit to one owner_id (recommended)")
    ap.add_argument("--sample", type=int, default=300, help="memories to sample")
    ap.add_argument("--pairs", type=int, default=5000, help="pairs to compare")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not args.dsn:
        raise SystemExit("Set DATABASE_URL or pass --dsn")

    cols = ", ".join(f"vec_{a}::text AS {a}" for a in AXES)
    where = "is_deleted = FALSE" + (" AND owner_id = $2" if args.owner else "")
    sql = f"SELECT {cols} FROM memory_nodes WHERE {where} ORDER BY random() LIMIT $1"  # noqa: S608
    params = [args.sample] + ([args.owner] if args.owner else [])

    conn = await asyncpg.connect(args.dsn)
    try:
        rows = await conn.fetch(sql, *params)
    finally:
        await conn.close()
    if len(rows) < 3:
        raise SystemExit(f"Need at least 3 memories, found {len(rows)}")

    vecs = {}
    for a in AXES:
        m = np.stack([_parse_vec(r[a]) for r in rows])
        vecs[a] = m / np.linalg.norm(m, axis=1, keepdims=True)

    rng = random.Random(args.seed)
    n = len(rows)
    pairs = [tuple(rng.sample(range(n), 2)) for _ in range(args.pairs)]
    i_idx = np.array([p[0] for p in pairs])
    j_idx = np.array([p[1] for p in pairs])
    sims = np.stack(
        [np.sum(vecs[a][i_idx] * vecs[a][j_idx], axis=1) for a in AXES]
    )  # shape (6, pairs)

    print(f"memories sampled: {n}   pairs: {len(pairs)}\n")
    corr = np.corrcoef(sims)
    print("Correlation of per-pair similarity between axes:")
    print(" " * 11 + "".join(f"{a[:9]:>10}" for a in AXES))
    for k, a in enumerate(AXES):
        print(f"{a[:10]:>10} " + "".join(f"{corr[k, m]:10.2f}" for m in range(6)))
    off = corr[~np.eye(6, dtype=bool)]
    print(f"\nmean off-diagonal correlation: {off.mean():.2f}  (min {off.min():.2f})")

    above = sims >= THRESHOLD
    any1 = above.any(axis=0)
    two = above.sum(axis=0) >= 2
    if any1.sum():
        print(
            f"pairs clearing {THRESHOLD} on >=1 axis: {int(any1.sum())}; "
            f"of those, also on >=2 axes: {100 * two.sum() / any1.sum():.0f}%"
        )
    print(
        "\nRough reading: mean correlation above ~0.9, or >=2-axis share near "
        "100%, means the axes are not behaving as separate channels."
    )


if __name__ == "__main__":
    asyncio.run(main())
