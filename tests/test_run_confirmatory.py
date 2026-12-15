"""Test pairing, run metadata and resuming sessions with the mock backend."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

from agents.config import load_models_config
from agents.logging_utils import RunLogger
from agents.model_client import ModelClient
from analysis import metrics as M
from experiments import preflight as PF
from experiments import run_confirmatory as RC

REPO_ROOT = Path(__file__).resolve().parent.parent

_TEST_SEED = 999000  # tagging + merge tests
SEED_RESUME = 999001  # resume test
SEED_FROZEN = 999002  # frozen-inputs test
SEED_BASE = 999003  # cross-model base-namespacing test
SEED_ABL = 999004  # ablation conditions


def _read_calls(run_id: str) -> list[dict]:
    path = RC.LOGS_DIR / run_id / "calls.jsonl"
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


@pytest.fixture(autouse=True)
def session_logs(tmp_path, monkeypatch):
    from agents import logging_utils

    monkeypatch.setattr(logging_utils, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(RC, "LOGS_DIR", tmp_path / "logs")


@pytest.mark.parametrize("commit", [None, "", "   ", "a", "deadbeef", "abc123def456EXTRA"])
def test_invalid_freeze_commit(commit):
    state = {"head": "abc123def456", "dirty": False, "porcelain": ""}
    with pytest.raises(SystemExit):
        RC.check_freeze(state, commit, enforce=True)


def test_freeze_guard():
    state = {"head": "abc123def456", "dirty": False, "porcelain": ""}
    for commit in (state["head"], "abc123d"):
        meta = RC.check_freeze(state, commit, enforce=True)
        assert meta["head"] == state["head"]
        assert meta["at_freeze_commit"] is True

    dirty = dict(state, dirty=True, porcelain=" M foo.py")
    with pytest.raises(SystemExit):
        RC.check_freeze(dirty, state["head"], enforce=True)
    meta = RC.check_freeze(dirty, None, enforce=False)
    assert meta["dirty"] is True
    assert meta["enforced"] is False
    assert meta["at_freeze_commit"] is False


def test_freeze_defaults():
    assert RC.resolve_freeze_commit("   ", REPO_ROOT) == RC.resolve_freeze_commit(None, REPO_ROOT)
    state = RC.git_state(REPO_ROOT)
    assert set(state) == {"head", "dirty", "porcelain"}
    assert isinstance(state["dirty"], bool)


def test_pairing():
    cells = RC.plan_cells(["cold", "conv", "ped"], replicates=3, base_seed=5)
    assert len(cells) == 9
    # replicate r: every condition shares seed = base + r, tagged replicate_id = r
    for r in range(3):
        rcells = [c for c in cells if c["replicate"] == r]
        seeds = {c["seed"] for c in rcells}
        assert seeds == {5 + r}, f"replicate {r}: all conditions share seed = base+{r} ({5 + r})"
    assert RC.cell_run_id(5, "conv", 2) == "conf-s5-conv-r2"
    # the primary namespace is byte-stable: no base, or an explicit empty base, both
    # reproduce the original id; a cross-model base prepends a disjoint segment.
    assert RC.cell_run_id(5, "conv", 2, "") == "conf-s5-conv-r2"
    assert RC.cell_run_id(5, "conv", 2, "gpt") == "conf-gpt-s5-conv-r2" and RC.cell_run_id(
        5, "conv", 2, "gpt"
    ) != RC.cell_run_id(5, "conv", 2), "a cross-model base namespaces the run id (disjoint from primary)"
    assert all(c["replicate"] in (0, 1, 2) for c in cells)
    assert len({c["run_id"] for c in cells}) == len(cells)


def test_tagging_every_call():
    models_cfg = load_models_config("configs/models.yaml")
    problems_list = RC.load_problems("domain/algebra/problems.yaml")
    freeze_meta = {"head": "test", "dirty": True, "at_freeze_commit": False}

    for cond in ("cold", "conv", "ped"):
        cell = {
            "condition": cond,
            "replicate": 0,
            "seed": _TEST_SEED,
            "run_id": RC.cell_run_id(_TEST_SEED, cond, 0),
        }
        RC.run_cell(
            cell,
            problems_list,
            models_cfg,
            backend="mock",
            max_train_turns=2,
            freeze_meta=freeze_meta,
            models_path="configs/models.yaml",
        )
        calls = _read_calls(cell["run_id"])
        assert len(calls) > 0, f"{cond}: produced calls"
        every_cond = all((c.get("tags") or {}).get("condition") == cond for c in calls)
        every_rid = all((c.get("tags") or {}).get("replicate_id") == 0 for c in calls)
        assert every_cond, f"{cond}: condition tagged on every call"
        assert every_rid, f"{cond}: replicate_id tagged on every call"
        # problem_id present on every student/tutor call (phase derives from component+role)
        pid_ok = all(
            (c.get("tags") or {}).get("problem_id")
            for c in calls
            if c.get("role") in ("student", "tutor")
        )
        assert pid_ok, f"{cond}: problem_id present on every student/tutor call"
        # consistent with metrics.py's readers (no conflicting source of truth)
        assert M.infer_condition(calls) == cond, f"{cond}: metrics.infer_condition reads the tag"
        assert M.infer_replicate_id(calls) == "0", f"{cond}: metrics.infer_replicate_id reads the tag"
        assert M.is_full_protocol(calls), f"{cond}: is a full-protocol session"

    # tagging holds for a NON-zero replicate id too (not just r=0), end-to-end
    cell2 = {
        "condition": "conv",
        "replicate": 2,
        "seed": _TEST_SEED + 2,
        "run_id": RC.cell_run_id(_TEST_SEED, "conv", 2),
    }
    RC.run_cell(
        cell2,
        problems_list,
        models_cfg,
        backend="mock",
        max_train_turns=2,
        freeze_meta=freeze_meta,
        models_path="configs/models.yaml",
    )
    calls2 = _read_calls(cell2["run_id"])
    assert all((c.get("tags") or {}).get("replicate_id") == 2 for c in calls2)
    assert M.infer_replicate_id(calls2) == "2"


def test_tagging_client_merge():
    models_cfg = load_models_config("configs/models.yaml")
    run_id = f"conf-s{_TEST_SEED}-merge-r0"
    logger = RunLogger(run_id)
    client = RC.TaggingClient(
        models_cfg=models_cfg,
        backend="mock",
        logger=logger,
        base_tags={"condition": "conv", "replicate_id": 3},
    )
    assert isinstance(client, ModelClient)
    client.complete(
        role="tutor",
        system="",
        messages=[{"role": "user", "content": "hi"}],
        seed=0,
        tags={"component": "conv_tutor", "problem_id": "train-1", "turn_index": 0},
        mock_meta={"canonical_answer": 12, "turn_index": 0},
    )
    rec = _read_calls(run_id)[-1]
    tags = rec.get("tags") or {}
    assert tags.get("condition") == "conv"
    assert tags.get("replicate_id") == 3
    assert (
        tags.get("component") == "conv_tutor"
        and tags.get("problem_id") == "train-1"
        and tags.get("turn_index") == 0
    ), "per-call tags preserved (no clobber)"


def test_base_namespacing():
    models_cfg = load_models_config("configs/models.yaml")
    problems_list = RC.load_problems("domain/algebra/problems.yaml")
    freeze_meta = {"head": "test", "dirty": True, "at_freeze_commit": False}

    # plan_cells with a base namespaces every run id and cannot collide with the
    # primary (base-less) grid at the same seed.
    primary = RC.plan_cells(["cold", "conv", "ped"], replicates=2, base_seed=SEED_BASE)
    based = RC.plan_cells(["cold", "conv", "ped"], replicates=2, base_seed=SEED_BASE, base="gpt")
    assert len({c["run_id"] for c in based}) == len(based)
    assert set(c["run_id"] for c in based).isdisjoint(c["run_id"] for c in primary)
    assert all(c["run_id"].startswith("conf-gpt-s") for c in based)

    cell = {
        "condition": "conv",
        "replicate": 0,
        "seed": SEED_BASE,
        "run_id": RC.cell_run_id(SEED_BASE, "conv", 0, "gpt"),
    }
    RC.run_cell(
        cell,
        problems_list,
        models_cfg,
        backend="mock",
        max_train_turns=2,
        freeze_meta=freeze_meta,
        models_path="configs/models.yaml",
        base="gpt",
    )
    calls = _read_calls(cell["run_id"])
    assert len(calls) > 0
    assert all((c.get("tags") or {}).get("base") == "gpt" for c in calls)
    assert all(
        (c.get("tags") or {}).get("condition") == "conv"
        and (c.get("tags") or {}).get("replicate_id") == 0
        for c in calls
    )
    meta = json.loads((RC.LOGS_DIR / cell["run_id"] / "confirmatory_meta.json").read_text())
    assert (
        meta.get("base") == "gpt" and meta.get("tutor_model") == models_cfg["roles"]["tutor"]["model"]
    ), "run meta records base + the tutor model id"

    cell0 = {
        "condition": "conv",
        "replicate": 1,
        "seed": SEED_BASE + 1,
        "run_id": RC.cell_run_id(SEED_BASE, "conv", 1),
    }
    RC.run_cell(
        cell0,
        problems_list,
        models_cfg,
        backend="mock",
        max_train_turns=2,
        freeze_meta=freeze_meta,
        models_path="configs/models.yaml",
    )
    calls0 = _read_calls(cell0["run_id"])
    assert all("base" not in (c.get("tags") or {}) for c in calls0)
    meta0 = json.loads((RC.LOGS_DIR / cell0["run_id"] / "confirmatory_meta.json").read_text())
    PRIMARY_META_KEYS = {
        "run_id",
        "condition",
        "replicate_id",
        "seed",
        "backend",
        "max_train_turns",
        "models_config",
        "freeze",
        "written_at",
    }
    assert "base" not in meta0 and "tutor_model" not in meta0, (
        "base-less meta omits base + tutor_model entirely (not present-as-null)"
    )
    assert set(meta0) == PRIMARY_META_KEYS


def test_tutor_only_drift():
    import copy

    primary = load_models_config("configs/models.yaml")
    assert RC.tutor_only_drift(copy.deepcopy(primary), primary) == []
    base_ok = copy.deepcopy(primary)
    base_ok["roles"]["tutor"]["model"] = "some-other-tutor-model"
    assert RC.tutor_only_drift(base_ok, primary) == []
    base_stu = copy.deepcopy(primary)
    base_stu["roles"]["student"]["model"] = "stronger-student"
    assert any("roles.student" in s for s in RC.tutor_only_drift(base_stu, primary))
    base_judge = copy.deepcopy(primary)
    base_judge["roles"]["judge"]["model"] = "different-judge"
    assert any("roles.judge" in s for s in RC.tutor_only_drift(base_judge, primary))
    base_temp = copy.deepcopy(primary)
    base_temp["roles"]["tutor"]["temperature"] = 0.99
    assert any("roles.tutor.temperature" in s for s in RC.tutor_only_drift(base_temp, primary))
    base_prov = copy.deepcopy(primary)
    stu_prov = base_prov["roles"]["student"].get("provider") or base_prov.get("provider")
    base_prov.setdefault("providers", {}).setdefault(stu_prov, {})["base_url"] = "http://drift"
    assert any("providers." in s for s in RC.tutor_only_drift(base_prov, primary))


def test_cell_meta_mismatch():
    d = RC.LOGS_DIR / "conf-s999003-metatest-r0"
    d.mkdir(parents=True, exist_ok=True)
    base_meta = {
        "condition": "conv",
        "replicate_id": 0,
        "seed": 5,
        "backend": "live",
        "max_train_turns": 4,
        "models_config": "configs/models.gpt.yaml",
        "base": "gpt",
        "tutor_model": "gpt-x",
        "freeze": {"head": "abc123def456"},
    }
    (d / "confirmatory_meta.json").write_text(json.dumps(base_meta))
    match = {
        "condition": "conv",
        "replicate_id": 0,
        "seed": 5,
        "backend": "live",
        "max_train_turns": 4,
        "models_config": "configs/models.gpt.yaml",
        "base": "gpt",
        "tutor_model": "gpt-x",
        "freeze_head": "abc123def456",
    }
    assert RC.cell_meta_mismatch(d, match) is None
    bad_model = dict(match, tutor_model="gpt-y")
    assert (RC.cell_meta_mismatch(d, bad_model) or "").startswith("tutor_model")
    bad_cfg = dict(match, models_config="configs/models.other.yaml")
    assert (RC.cell_meta_mismatch(d, bad_cfg) or "").startswith("models_config")
    bad_freeze = dict(match, freeze_head="deadbeefcafe9")
    assert "freeze head" in (RC.cell_meta_mismatch(d, bad_freeze) or "")
    legacy = {
        "condition": "conv",
        "replicate_id": 0,
        "seed": 5,
        "backend": "mock",
        "max_train_turns": 4,
        "models_config": "configs/models.yaml",
        "freeze": {"head": "abc123def456"},
    }
    (d / "confirmatory_meta.json").write_text(json.dumps(legacy))
    exp_primary = {
        "condition": "conv",
        "replicate_id": 0,
        "seed": 5,
        "backend": "mock",
        "max_train_turns": 4,
        "models_config": "configs/models.yaml",
        "base": None,
        "tutor_model": "claude-sonnet-4-6",
    }
    assert RC.cell_meta_mismatch(d, exp_primary) is None
    exp_base = {
        "condition": "conv",
        "replicate_id": 0,
        "seed": 5,
        "backend": "mock",
        "max_train_turns": 4,
        "models_config": "configs/models.yaml",
        "base": "gpt",
        "tutor_model": "gpt-x",
    }
    assert (
        RC.cell_meta_mismatch(d, exp_base, require_present=("base", "tutor_model")) or ""
    ).startswith("base")
    shutil.rmtree(d, ignore_errors=True)


def test_protocol_knob_drift():
    from types import SimpleNamespace

    def ns(**kw):
        base = dict(domain="domain/algebra/problems.yaml", replicates=10, base_seed=0, max_train_turns=4)
        base.update(kw)
        return SimpleNamespace(**base)

    assert RC.protocol_knob_drift(ns(), ["cold", "conv", "ped"]) == []
    assert any(
        "--domain" in s for s in RC.protocol_knob_drift(ns(domain="other.yaml"), ["cold", "conv", "ped"])
    )
    assert any("--conditions" in s for s in RC.protocol_knob_drift(ns(), ["conv", "ped"]))
    assert any(
        "--replicates" in s for s in RC.protocol_knob_drift(ns(replicates=5), ["cold", "conv", "ped"])
    )
    assert any(
        "--base-seed" in s for s in RC.protocol_knob_drift(ns(base_seed=7), ["cold", "conv", "ped"])
    )
    assert any(
        "--max-train-turns" in s
        for s in RC.protocol_knob_drift(ns(max_train_turns=6), ["cold", "conv", "ped"])
    )


def test_base_pooling_guard():
    from analysis import compute_metrics as CM

    models_cfg = load_models_config("configs/models.yaml")
    problems_list = RC.load_problems("domain/algebra/problems.yaml")
    fm = {"head": "test", "dirty": True, "at_freeze_commit": False}
    pc = {
        "condition": "conv",
        "replicate": 0,
        "seed": SEED_BASE,
        "run_id": RC.cell_run_id(SEED_BASE, "conv", 0),
    }
    bc = {
        "condition": "conv",
        "replicate": 0,
        "seed": SEED_BASE,
        "run_id": RC.cell_run_id(SEED_BASE, "conv", 0, "gpt"),
    }
    RC.run_cell(pc, problems_list, models_cfg, "mock", 2, fm, "configs/models.yaml")
    RC.run_cell(bc, problems_list, models_cfg, "mock", 2, fm, "configs/models.yaml", base="gpt")
    assert CM._session_base(_read_calls(pc["run_id"])) == "primary"
    assert CM._session_base(_read_calls(bc["run_id"])) == "gpt"
    out = RC.LOGS_DIR / "conf-s999003-poolout"

    def _run(run_ids):
        saved = sys.argv
        sys.argv = ["compute_metrics", *[str(RC.LOGS_DIR / x) for x in run_ids], "--out", str(out)]
        try:
            CM.main()
            return False
        except SystemExit:
            return True
        finally:
            sys.argv = saved

    assert _run([pc["run_id"], bc["run_id"]])
    assert not _run([bc["run_id"]])
    summ = json.loads((out / "metrics_summary.json").read_text())
    assert summ.get("base") == "gpt"
    shutil.rmtree(out, ignore_errors=True)


def test_resume_missing_only():
    models_cfg = load_models_config("configs/models.yaml")
    problems_list = RC.load_problems("domain/algebra/problems.yaml")
    freeze_meta = {"head": "test", "dirty": True, "at_freeze_commit": False}
    cells = RC.plan_cells(["cold", "conv"], replicates=1, base_seed=SEED_RESUME)

    # initially nothing is complete
    assert all(not RC.cell_complete(RC.LOGS_DIR / c["run_id"]) for c in cells)

    # run just the cold cell
    cold = next(c for c in cells if c["condition"] == "cold")
    RC.run_cell(cold, problems_list, models_cfg, "mock", 2, freeze_meta, "configs/models.yaml")
    done = [c for c in cells if RC.cell_complete(RC.LOGS_DIR / c["run_id"])]
    todo = [c for c in cells if c not in done]
    assert [c["condition"] for c in done] == ["cold"]
    assert [c["condition"] for c in todo] == ["conv"]

    # Resuming a partial cell replaces its incomplete log.
    conv = next(c for c in cells if c["condition"] == "conv")
    cdir = RC.LOGS_DIR / conv["run_id"]
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "calls.jsonl").write_text('{"seq": 1, "marker": "STALE_PARTIAL"}\n')
    assert not RC.cell_complete(cdir)
    RC.run_cell(conv, problems_list, models_cfg, "mock", 2, freeze_meta, "configs/models.yaml")
    txt = (cdir / "calls.jsonl").read_text()
    assert "STALE_PARTIAL" not in txt
    assert RC.cell_complete(cdir)
    # single replicate_id only (no mixing): every call tags replicate_id = 0
    calls = _read_calls(conv["run_id"])
    assert {(c.get("tags") or {}).get("replicate_id") for c in calls} == {0}

    # Write metadata last so an interrupted run can resume.
    meta_path = cdir / "confirmatory_meta.json"
    saved = meta_path.read_text()
    meta_path.unlink()
    assert not RC.cell_complete(cdir)
    meta_path.write_text(saved)
    assert RC.cell_complete(cdir)


FROZEN_INPUTS = (
    "domain/algebra/problems.yaml",
    "configs/models.yaml",
    "configs/conv_tutor.yaml",
    "configs/ped_full.yaml",
    "supplement/judge_rubric.md",
    "supplement/independence_rubric.md",
    "supplement/prompts.md",
)


def _hash_frozen() -> dict:
    out = {}
    for rel in FROZEN_INPUTS:
        p = REPO_ROOT / rel
        if p.exists():
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def test_frozen_inputs_untouched():
    before = _hash_frozen()
    assert len(before) >= 3
    models_cfg = load_models_config("configs/models.yaml")
    problems_list = RC.load_problems("domain/algebra/problems.yaml")
    freeze_meta = {"head": "test", "dirty": True, "at_freeze_commit": False}
    cell = {
        "condition": "ped",
        "replicate": 0,
        "seed": SEED_FROZEN,
        "run_id": RC.cell_run_id(SEED_FROZEN, "ped", 0),
    }
    RC.run_cell(cell, problems_list, models_cfg, "mock", 2, freeze_meta, "configs/models.yaml")
    after = _hash_frozen()
    assert before == after


def test_preflight_gate_exit():
    assert PF.preflight_exit_code("live", {"a": True, "b": True}) == 0
    assert PF.preflight_exit_code("live", {"a": True, "b": False}) == 1
    assert PF.preflight_exit_code("live", {"a": True, "b": None}) == 0
    assert PF.preflight_exit_code("mock", {"a": False}) == 0


def test_provider_key_precheck():
    import os

    cfg = load_models_config("configs/models.yaml")  # student -> openrouter (OPENROUTER_API_KEY)
    saved = os.environ.pop("OPENROUTER_API_KEY", None)
    try:
        miss = RC.missing_provider_keys(cfg, ("student",))
        assert any(e == "OPENROUTER_API_KEY" for _, _, e in miss)
        os.environ["OPENROUTER_API_KEY"] = "x"
        miss2 = RC.missing_provider_keys(cfg, ("student",))
        assert all(e != "OPENROUTER_API_KEY" for _, _, e in miss2)
    finally:
        os.environ.pop("OPENROUTER_API_KEY", None)
        if saved is not None:
            os.environ["OPENROUTER_API_KEY"] = saved


def test_ablation_run_ids():
    # ablation ids use the abl- namespace, disjoint from the primary conf- cells at the
    # same seed, so a primary glob (logs/conf-s0-*) never picks up an ablation cell.
    assert RC.cell_run_id(0, "ped_no_gate", 0, ablation=True) == "abl-s0-ped_no_gate-r0"
    assert RC.cell_run_id(0, "conv_socratic", 2, ablation=True) != RC.cell_run_id(0, "conv", 2)
    assert RC.cell_run_id(5, "conv", 2) == "conf-s5-conv-r2"
    # plan_cells pairs each ablation replicate r with seed = base_seed + r (same schedule
    # as the primary), tagged replicate_id = r, so it pairs with the frozen primary cell.
    cells = RC.plan_cells(list(RC.ABLATION_CONDITIONS), replicates=2, base_seed=0, ablation=True)
    assert len(cells) == len(RC.ABLATION_CONDITIONS) * 2
    for r in range(2):
        seeds = {c["seed"] for c in cells if c["replicate"] == r}
        assert seeds == {r}, f"ablation replicate {r}: all conditions share seed = 0+{r}"
    assert all(c["run_id"].startswith("abl-s") for c in cells)
    primary = RC.plan_cells(["cold", "conv", "ped"], replicates=2, base_seed=0)
    assert set(c["run_id"] for c in cells).isdisjoint(c["run_id"] for c in primary)


def test_ablation_build_tutor():
    from agents.conv_tutor import ConvTutor
    from agents.ped_ablations import PedTutorVariant

    cli = RC.TaggingClient(
        models_cfg=load_models_config("configs/models.yaml"), backend="mock", logger=None, base_tags={}
    )
    assert RC.build_tutor("cold", cli) is None
    assert type(RC.build_tutor("conv", cli)) is ConvTutor
    cs = RC.build_tutor("conv_socratic", cli)
    assert isinstance(cs, ConvTutor) and "Socratic" in cs.system_prompt, (
        "conv_socratic -> ConvTutor with the socratic prompt config"
    )
    for cond, variant in (
        ("ped_no_gate", "no_gate"),
        ("ped_no_tracker", "no_tracker"),
        ("ped_no_cascade", "no_cascade"),
    ):
        pv = RC.build_tutor(cond, cli)
        assert isinstance(pv, PedTutorVariant) and pv.variant == variant, (
            f"{cond} -> PedTutorVariant(variant={variant})"
        )


def test_ablation_end_to_end_tags():
    models_cfg = load_models_config("configs/models.yaml")
    problems_list = RC.load_problems("domain/algebra/problems.yaml")
    freeze_meta = {"head": "test", "dirty": True, "at_freeze_commit": False}
    # expected per-visible-turn model-call count per condition (metrics n_model_calls per turn)
    per_turn_calls = {
        "conv_socratic": 1,
        "conv_no_final_answer": 1,
        "ped_no_gate": 2,
        "ped_no_cascade": 2,
        "ped_no_tracker": 1,
    }
    dropped = {
        "ped_no_gate": "deferral_gate",
        "ped_no_cascade": "hint_cascade",
        "ped_no_tracker": "state_tracker",
    }
    for cond in RC.ABLATION_CONDITIONS:
        run_id = RC.cell_run_id(SEED_ABL, cond, 0, ablation=True)
        cell = {"condition": cond, "replicate": 0, "seed": SEED_ABL, "run_id": run_id}
        RC.run_cell(
            cell,
            problems_list,
            models_cfg,
            backend="mock",
            max_train_turns=2,
            freeze_meta=freeze_meta,
            models_path="configs/models.yaml",
        )
        calls = _read_calls(run_id)
        assert len(calls) > 0, f"{cond}: produced calls"
        assert all((c.get("tags") or {}).get("condition") == cond for c in calls), (
            f"{cond}: condition tagged on every call"
        )
        assert M.infer_condition(calls) == cond, (
            f"{cond}: metrics.infer_condition reads the ablation tag"
        )
        assert M.is_full_protocol(calls), f"{cond}: is a full-protocol session"
        assert all("base" not in (c.get("tags") or {}) for c in calls), (
            f"{cond}: NO base tag (ablations are primary-base, never pooled away)"
        )
        # the visible training turns are recognized by metrics, with the per-variant call
        # count (use the canonical seq-sorted + problem-id-resolved path, as analyze_session
        # does -- raw unsorted calls would group across problems on a null pid).
        mcalls = M.load_calls(RC.LOGS_DIR / run_id)
        M.resolve_problem_ids(mcalls)
        vts = M.visible_tutor_turns(mcalls)
        assert len(vts) > 0, f"{cond}: visible tutor turns recognized"
        assert all(v.n_model_calls == per_turn_calls[cond] for v in vts), (
            f"{cond}: per-visible-turn n_model_calls == {per_turn_calls[cond]}"
        )
        # ped node-drops: the dropped node's tag never appears in any logged call
        if cond in dropped:
            nodes = {(c.get("tags") or {}).get("node") for c in calls if c.get("role") == "tutor"}
            assert dropped[cond] not in nodes, f"{cond}: dropped node {dropped[cond]} never logged"
        # meta records the ablation condition (completion sentinel)
        meta = json.loads((RC.LOGS_DIR / run_id / "confirmatory_meta.json").read_text())
        assert meta.get("condition") == cond and meta.get("replicate_id") == 0 and "base" not in meta, (
            f"{cond}: meta records the condition + replicate"
        )


def test_ablation_guards():
    saved = sys.argv

    def _status_exits(argv):
        sys.argv = ["run_confirmatory", "--status", "--backend", "mock", *argv]
        try:
            RC.main()
            return False
        except SystemExit:
            return True
        finally:
            sys.argv = saved

    assert _status_exits(["--conditions", "conv,ped_no_gate"])
    assert _status_exits(["--conditions", "ped_no_gate", "--base", "gpt"])
    assert not _status_exits(["--conditions", "ped_no_gate,conv_socratic", "--replicates", "1"])
    assert _status_exits(["--conditions", "ped_no_banana"])

    # the live ablation protocol guard (knobs the freeze guard does not see)
    from types import SimpleNamespace

    def ns(**kw):
        base = dict(
            domain="domain/algebra/problems.yaml",
            replicates=10,
            base_seed=0,
            max_train_turns=4,
            models="configs/models.yaml",
        )
        base.update(kw)
        return SimpleNamespace(**base)

    abl = list(RC.ABLATION_CONDITIONS)
    assert RC.ablation_protocol_drift(ns(), abl) == []
    assert any("not pre-registered" in s for s in RC.ablation_protocol_drift(ns(), abl + ["conv"]))
    assert any(
        "--models" in s for s in RC.ablation_protocol_drift(ns(models="configs/models.gpt.yaml"), abl)
    )
    assert any("--replicates" in s for s in RC.ablation_protocol_drift(ns(replicates=5), abl))
    # ablation freeze-tag fallback is the ablation freeze, never the confirmatory one
    assert RC.resolve_freeze_commit("abc123def456", REPO_ROOT, RC.ABLATION_FREEZE_TAG) == "abc123def456"
