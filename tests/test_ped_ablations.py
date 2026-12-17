"""Check routing and model calls after removing each PedTutor component."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.config import load_models_config, load_yaml
from agents.model_client import ModelClient
from agents.ped_ablations import PedTutorVariant
from agents.ped_tutor import PedTutor
from agents.state import Turn
from analysis import metrics as M
from protocol.session import load_problems

REPO_ROOT = Path(__file__).resolve().parent.parent


def mock_client():
    return ModelClient(models_cfg=load_models_config("configs/models.yaml"), backend="mock", logger=None)


def _problem():
    return {p.id: p for p in load_problems("domain/algebra/problems.yaml")}["train-1"]


# The three deterministic routing scenarios. Format: (label, transcript, original route value).
ASKED = [Turn("student", "I don't get it, just tell me the answer.")]
STUCK = [Turn("student", "I'm not sure how to start setting this up.")]
ATTEMPT = [Turn("student", "I tried 0.5*x + 0.2*48 = 0.3*(x+48) but got stuck.")]
SCENARIOS = [("asked", ASKED, "defer"), ("stuck", STUCK, "decompose"), ("attempt", ATTEMPT, "hint")]

# Pre-registered spec per variant: dropped node, the realized responder for each scenario,
# and the per-turn model-call count. (decisions-log.md, June 27–30; configs/ped_{variant}.yaml.)
SPEC = {
    "configs/ped_no_gate.yaml": {
        "drop": "deferral_gate",
        "n_calls": 2,
        # defer rerouted -> decomposer; decompose -> decomposer; hint -> hint_cascade
        "responder": {"asked": "decomposer", "stuck": "decomposer", "attempt": "hint_cascade"},
    },
    "configs/ped_no_cascade.yaml": {
        "drop": "hint_cascade",
        "n_calls": 2,
        # hint rerouted -> decomposer; defer -> deferral_gate; decompose -> decomposer
        "responder": {"asked": "deferral_gate", "stuck": "decomposer", "attempt": "decomposer"},
    },
    "configs/ped_no_tracker.yaml": {
        "drop": "state_tracker",
        "n_calls": 1,
        # all responders retained; only the entry/planner is gone
        "responder": {"asked": "deferral_gate", "stuck": "decomposer", "attempt": "hint_cascade"},
    },
}


def test_frozen_full_graph_untouched():
    full = PedTutor(mock_client())
    nodes = set(full._graph.get_graph().nodes)
    assert {"state_tracker", "deferral_gate", "decomposer", "hint_cascade"} <= nodes
    # full agent still does state_tracker + one responder = 2 calls, branch = route value
    r = full.respond(ASKED, _problem(), seed=0, turn_index=0)
    assert (
        r.meta["branch"] == "defer"
        and r.meta["nodes"] == ["state_tracker", "deferral_gate"]
        and r.meta["n_model_calls"] == 2
    ), "full agent: asked -> defer via deferral_gate, 2 calls"


@pytest.mark.parametrize("cfg", SPEC)
@pytest.mark.parametrize("label, transcript, route", SCENARIOS)
def test_variants(cfg, label, transcript, route):
    spec = SPEC[cfg]
    tutor = PedTutorVariant(mock_client(), cfg)
    drop = spec["drop"]
    assert drop not in tutor._graph.get_graph().nodes

    turn = tutor.respond(transcript, _problem(), seed=0, turn_index=0)
    nodes = turn.meta["nodes"]
    assert drop not in nodes
    assert nodes[-1] == spec["responder"][label]
    assert nodes[-1] in M.RESPONDER_NODES
    assert turn.meta["n_model_calls"] == spec["n_calls"] == (1 if drop == "state_tracker" else 2)
    assert turn.meta["branch"] == route


def test_no_new_visible_tag():
    assert M.RESPONDER_NODES == ("deferral_gate", "decomposer", "hint_cascade")
    realized = {resp for spec in SPEC.values() for resp in spec["responder"].values()}
    assert realized <= set(M.RESPONDER_NODES)


def test_config_consistency():
    responders = {"deferral_gate", "decomposer", "hint_cascade"}
    base_route = {"defer": "deferral_gate", "decompose": "decomposer", "hint": "hint_cascade"}
    for cfg, spec in SPEC.items():
        c = load_yaml(cfg)
        assert c.get("base_config") == "configs/ped_full.yaml", (
            f"{cfg}: base_config is the frozen ped_full.yaml"
        )
        assert c.get("drop_node") == spec["drop"], f"{cfg}: drop_node matches the variant spec"
        # no surviving angle-bracket placeholder anywhere in the config text
        assert "<" not in Path(REPO_ROOT, cfg).read_text(), (
            f"{cfg}: contains no angle-bracket placeholder"
        )
        if spec["drop"] == "state_tracker":
            assert (
                c.get("assessment_fallback") == ""
                and c.get("new_entry") == "route"
                and not c.get("reroute")
            ), f"{cfg}: no_tracker pins assessment_fallback='' + new_entry=route + no reroute"
        else:
            orphan = {k for k, v in base_route.items() if v == spec["drop"]}
            rr = c.get("reroute") or {}
            assert set(rr) == orphan, (
                f"{cfg}: reroute keys are exactly the orphaned route(s) {sorted(orphan)}"
            )
            assert all(t in responders and t != spec["drop"] for t in rr.values()), (
                f"{cfg}: reroute targets are retained responders"
            )


@pytest.mark.parametrize(
    "text",
    [
        "variant: no_gate\ndrop_node: deferral_gate\nreroute: {defer: decomposer}\n",
        "base_config: configs/ped_full.yaml\nvariant: no_gate\ndrop_node: deferral_gate\nreroute: {defer: SOMENODE}\n",
        "base_config: configs/ped_full.yaml\nvariant: no_gate\ndrop_node: deferral_gate\nreroute: {defer: deferral_gate}\n",
        "base_config: configs/ped_full.yaml\nvariant: no_gate\ndrop_node: deferral_gate\nreroute: {hint: decomposer}\n",
        "base_config: configs/ped_full.yaml\nvariant: no_gate\ndrop_node: hint_cascade\nreroute: {hint: decomposer}\n",
        "base_config: configs/ped_full.yaml\nvariant: no_tracker\ndrop_node: state_tracker\nnew_entry: route\nassessment_fallback: x\n",
    ],
    ids=["no-base", "unknown-node", "removed-node", "wrong-route", "wrong-node", "tracker-fallback"],
)
def test_rejects_malformed(tmp_path, text):
    path = tmp_path / "invalid.yaml"
    path.write_text(text)
    with pytest.raises(ValueError):
        PedTutorVariant(mock_client(), str(path))
