"""Benchmark harness pieces that need no database: loaders, scoring, fakes."""

import json
from datetime import datetime

import pytest

from benchmarks.datasets import (
    SYNTHETIC,
    load_locomo,
    load_longmemeval,
    parse_locomo_date,
    parse_longmemeval_date,
)
from benchmarks.embedders import FakeEmbedder, fake_classifier
from benchmarks.scoring import aggregate, rank_units, score_question


def test_date_parsing():
    assert parse_longmemeval_date("2024/02/01 (Thu) 09:15") == datetime(2024, 2, 1, 9, 15)
    assert parse_locomo_date("7:30 pm on 20 January, 2024") == datetime(2024, 1, 20, 19, 30)
    assert parse_locomo_date("not a date") is None
    assert parse_longmemeval_date(None) is None


def test_longmemeval_loader_fixture():
    eps = load_longmemeval(SYNTHETIC["longmemeval"])
    assert [e.eid for e in eps] == ["synth_q1", "synth_q2", "synth_q3_abs"]
    q1 = eps[0].questions[0]
    assert q1.evidence_turns == {"s_garden#0"}
    assert q1.evidence_sessions == {"s_garden"}
    assert eps[0].now == datetime(2024, 3, 10, 18, 0)
    assert len(eps[0].turns) == 9
    # Abstention questions carry no evidence, so they are not scored.
    assert not eps[2].questions[0].evidence_turns
    assert eps[2].questions[0].category.endswith("_abs")


def test_longmemeval_roles_filter_keeps_evidence(tmp_path):
    data = json.loads(SYNTHETIC["longmemeval"].read_text())
    p = tmp_path / "lme.json"
    p.write_text(json.dumps(data[:1]))
    ep = load_longmemeval(p, roles=("user",))[0]
    assert all(t.speaker == "user" for t in ep.turns)
    assert ep.questions[0].evidence_turns == {"s_garden#0"}


def test_locomo_loader_fixture():
    ep = load_locomo(SYNTHETIC["locomo"])[0]
    assert [t.key for t in ep.turns][:3] == ["D1:1", "D1:2", "D1:3"]
    assert "shares an image" in next(t.text for t in ep.turns if t.key == "D2:3")
    multi = ep.questions[3]
    assert multi.evidence_turns == {"D2:3", "D3:2"}
    assert multi.evidence_sessions == {"session_2", "session_3"}
    assert ep.now == datetime(2024, 3, 3, 14, 15)


def test_locomo_packed_evidence_ids(tmp_path):
    p = tmp_path / "l.json"
    p.write_text(json.dumps([{
        "sample_id": "x",
        "conversation": {"speaker_a": "A", "speaker_b": "B",
                         "session_1": [{"speaker": "A", "dia_id": "D1:1", "text": "hi"}]},
        "qa": [{"question": "q", "answer": "a", "evidence": ["D1:1; D1:2"], "category": 1}],
    }]))
    assert load_locomo(p)[0].questions[0].evidence_turns == {"D1:1", "D1:2"}


def test_scoring():
    from benchmarks.datasets import Question

    q = Question("q", "?", "c", evidence_turns={"a", "c"}, evidence_sessions={"s1"})
    node_keys = {1: {"b"}, 2: {"a"}, 3: {"c", "d"}}
    turns, sessions = rank_units([1, 2, 3], node_keys, {"a": "s1", "b": "s2", "c": "s1", "d": "s1"})
    assert turns == ["b", "a", "c", "d"]
    assert sessions == ["s2", "s1"]
    m = score_question(q, turns, sessions, [1, 2, 3])
    assert m["turn_hit@1"] == 0.0 and m["turn_hit@2"] == 1.0
    assert m["turn_recall@2"] == 0.5 and m["turn_recall@3"] == 1.0
    assert m["turn_all@3"] == 1.0
    assert m["session_hit@1"] == 0.0 and m["session_hit@2"] == 1.0
    assert score_question(Question("n", "?", "c"), turns, sessions, [1]) is None
    agg = aggregate([("x", m), ("y", {"turn_hit@1": 1.0})])
    assert agg["__all__"]["n"] == 2 and agg["__all__"]["turn_hit@1"] == 0.5


async def test_fake_embedder_is_deterministic_and_lexical():
    e = FakeEmbedder(64)
    a, a2, b, c = await e.embed(["red shed paint", "red shed paint", "red shed", "train trip"])
    assert a == a2
    dot = lambda x, y: sum(i * j for i, j in zip(x, y, strict=True))  # noqa: E731
    assert dot(a, b) > dot(a, c)
    assert abs(dot(a, a) - 1.0) < 1e-9


@pytest.mark.parametrize("b,expect_edge", [
    ("painted the garden shed green", True),
    ("booked a train to the coast", False),
])
async def test_fake_classifier(b, expect_edge):
    prompt = (
        'MEMORY A (new): "painted the garden shed dark green"\n'
        f'MEMORY B (existing): "{b}"\n'
    )
    out = json.loads(await fake_classifier(prompt))
    assert bool(out["semantic"]) is expect_edge


def test_configs_relative_to_defaults():
    from benchmarks.harness import config_flags, flag_defaults

    d = flag_defaults()
    assert d["engram_flag_spreading_activation"] is True
    assert d["engram_flag_attractor"] is False
    assert d["engram_flag_reconsolidation"] is False
    assert config_flags("full", {}) == d
    assert all(config_flags("all_on", {}).values())
    recon_off = config_flags("all_on", {"engram_flag_reconsolidation": False})
    assert recon_off["engram_flag_reconsolidation"] is False
    assert all(v for k, v in recon_off.items() if k != "engram_flag_reconsolidation")
    no_spread = config_flags("no_spreading", {})
    assert no_spread == {**d, "engram_flag_spreading_activation": False}
    assert config_flags("no_edge_decay", {})["engram_flag_edge_decay"] is False
    # Overrides change the base; a config's own setting still wins.
    over = config_flags("no_spreading", {"engram_flag_stdp": True,
                                         "engram_flag_spreading_activation": True})
    assert over["engram_flag_stdp"] is True
    assert over["engram_flag_spreading_activation"] is False


def test_plan_runs_link_axis():
    from benchmarks.harness import plan_runs

    names = [r for r, _, _ in plan_runs(["full", "all_on", "no_spreading", "single_vector"], True)]
    assert names == ["full/links", "full/nolinks", "all_on/links", "all_on/nolinks",
                     "no_spreading/links", "single_vector"]
    names = [r for r, _, _ in plan_runs(["full", "no_spreading"], False)]
    assert names == ["full/nolinks", "no_spreading/nolinks"]
    # single_mode has no link variants: it runs without links.
    assert plan_runs(["single_mode"], True) == [("single_mode", "single_mode", None)]


def test_meter_cap_is_sticky_and_reports_per_memory():
    from benchmarks.cost import Meter, SpendCapReached

    m = Meter(cap_usd=0.001)
    m.check("embeddings", 1000)
    m.record("embeddings", 1000, 0, from_provider=True)
    with pytest.raises(SpendCapReached):
        m.check("classification", 10_000, 60)
    with pytest.raises(SpendCapReached):
        m.check("embeddings", 1)  # stays stopped
    r = m.report(memories=10)
    assert r["embeddings"]["token_source"] == "provider"
    assert r["embeddings"]["per_memory"]["input_tokens"] == 100
    assert r["embeddings"]["per_1k_memories"]["input_tokens"] == 100_000


async def test_metered_wrappers_count_and_estimate():
    from benchmarks.cost import Meter
    from benchmarks.embedders import (
        CachedEmbedder,
        FakeClassifier,
        MeteredClassifier,
        MeteredEmbedder,
    )

    m = Meter()
    e = CachedEmbedder(MeteredEmbedder(FakeEmbedder(8), m))
    await e.embed(["a b", "c"])
    await e.embed(["a b"])  # cached: no new call
    assert m.embeddings.calls == 1 and m.embeddings.token_source() == "estimated"
    c = MeteredClassifier(FakeClassifier(), m)
    await c('MEMORY A (new): "x"\nMEMORY B (existing): "y"\n')
    assert m.classification.calls == 1 and m.classification.output_tokens > 0


def test_dry_run_estimate_needs_no_db_or_network():
    import asyncio
    import os

    import structlog

    from benchmarks.harness import main

    env, log_cfg = dict(os.environ), structlog.get_config()
    try:
        r = asyncio.run(main(["--smoke", "--dry-run-estimate"]))
    finally:
        os.environ.clear()
        os.environ.update(env)
        structlog.configure(**log_cfg)
    cost = r["cost"]
    assert r["mode"] == "dry-run-estimate"
    assert cost["embeddings"]["calls"] > 0 and cost["classification"]["calls"] > 0
    assert cost["embeddings"]["token_source"] == "estimated"


def test_network_flags_require_a_cap():
    from benchmarks.harness import _parse_args

    with pytest.raises(SystemExit):
        _parse_args(["--smoke", "--dsn", "x", "--allow-network"])
    with pytest.raises(SystemExit):
        _parse_args(["--dataset", "locomo", "--data", "f", "--dsn", "x", "--embedder", "provider"])
    a = _parse_args(["--dataset", "locomo", "--data", "f", "--embedder", "provider",
                     "--classifier", "provider", "--dry-run-estimate"])
    assert a.dry_run_estimate and not a.allow_network


def test_cue_axis_routing():
    from benchmarks.harness import cue_axis_for

    assert cue_axis_for("When did Alex start the pottery class?") == "temporal"
    assert cue_axis_for("How did Sam feel after the agility trial?") == "emotional"
    assert cue_axis_for("How does Alex glaze the mugs?") == "procedural"
    assert cue_axis_for("What is the name of Sam's dog?") == "sensory"
    assert cue_axis_for("What did Alex do at the community centre?") == "action"
    assert cue_axis_for("What is Sam's job?") == "semantic"


def test_cue_configs_plan_one_nolinks_run_each():
    from benchmarks.harness import config_flags, plan_runs

    assert plan_runs(["cue_axis", "cue_weighted"], have_classifier=True) == [
        ("cue_axis/nolinks", "cue_axis", "nolinks"),
        ("cue_weighted/nolinks", "cue_weighted", "nolinks"),
    ]
    assert config_flags("cue_weighted", {})["engram_flag_context_retrieval"] is True
