"""PedTutor variants that remove one graph node (§14).

The no_gate and no_cascade variants redirect the affected route to the
decomposer. Both retain two calls per turn. The no_tracker variant routes
directly to a responder with an empty assessment and uses one call per turn.
The branch tag records the original routing decision. The node tag records
which responder wrote the reply.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .config import load_yaml
from .model_client import ModelClient
from .ped_tutor import PedState, PedTutor

# Map routing decisions to the corresponding responder in the full graph.
_BASE_ROUTE = {"defer": "deferral_gate", "decompose": "decomposer", "hint": "hint_cascade"}
_RESPONDERS = ("deferral_gate", "decomposer", "hint_cascade")
_ALL_NODES = ("state_tracker",) + _RESPONDERS
_VARIANTS = {
    "no_gate": "deferral_gate",
    "no_cascade": "hint_cascade",
    "no_tracker": "state_tracker",
}


class PedTutorVariant(PedTutor):
    """Read the base graph configuration and the node removal from a variant file."""

    def __init__(self, client: ModelClient, config_path: str):
        vcfg = load_yaml(config_path)
        self.variant = vcfg.get("variant")
        self.drop_node = vcfg.get("drop_node")
        self.reroute = dict(vcfg.get("reroute") or {})
        self.new_entry = vcfg.get("new_entry")
        self.assessment_fallback = vcfg.get("assessment_fallback", "")
        base_config = vcfg.get("base_config")
        if not base_config:
            raise ValueError(f"{config_path}: ablation config must name a frozen `base_config`")
        self._validate(config_path)
        # The base constructor calls this subclass's _build_graph using the fields above.
        super().__init__(client, config_path=base_config)
        self.name = f"ped_{self.variant}"

    # ------------------------------------------------------------- validation
    def _validate(self, config_path: str) -> None:
        """Check the removed node and the routing rules for this variant."""
        if self.variant not in _VARIANTS:
            raise ValueError(
                f"{config_path}: variant={self.variant!r} must be one of {sorted(_VARIANTS)}")
        if self.drop_node != _VARIANTS[self.variant]:
            raise ValueError(
                f"{config_path}: variant {self.variant!r} must drop "
                f"{_VARIANTS[self.variant]!r}, not {self.drop_node!r}")
        if self.drop_node == "state_tracker":
            # Without the tracker, format_assessment receives an empty string.
            if self.reroute:
                raise ValueError(
                    f"{config_path}: no_tracker drops the entry node, not a responder; it "
                    f"must not declare a `reroute` (got {self.reroute!r})")
            if self.assessment_fallback != "":
                raise ValueError(
                    f"{config_path}: no_tracker assessment_fallback is pinned to \"\" "
                    f"(the empty assessment); got {self.assessment_fallback!r}")
            if self.new_entry != "route":
                raise ValueError(
                    f"{config_path}: no_tracker new_entry is pinned to 'route' "
                    f"(START routes directly to the responder); got {self.new_entry!r}")
        else:
            # Only routes to the removed responder need a new destination.
            orphan_keys = {k for k, v in _BASE_ROUTE.items() if v == self.drop_node}
            if set(self.reroute) != orphan_keys:
                raise ValueError(
                    f"{config_path}: reroute keys {sorted(self.reroute)} must be exactly the "
                    f"orphaned route value(s) {sorted(orphan_keys)} of the dropped "
                    f"{self.drop_node!r}")
            for k, tgt in self.reroute.items():
                if tgt not in _RESPONDERS or tgt == self.drop_node:
                    raise ValueError(
                        f"{config_path}: reroute {k!r}->{tgt!r} must land on a RETAINED "
                        f"responder in {_RESPONDERS} (not the dropped node, not a new tag)")

    # ----------------------------------------------------------------- graph
    def _build_graph(self):
        """Build a graph containing the remaining nodes and their routes."""
        node_fns = {
            "state_tracker": self._state_tracker,
            "deferral_gate": self._deferral_gate,
            "decomposer": self._decomposer,
            "hint_cascade": self._hint_cascade,
        }
        g = StateGraph(PedState)

        if self.drop_node == "state_tracker":
            # Without the tracker, routing starts at the first responder.
            for n in _RESPONDERS:
                g.add_node(n, node_fns[n])
            g.set_conditional_entry_point(self._route, dict(_BASE_ROUTE))
            for n in _RESPONDERS:
                g.add_edge(n, END)
        else:
            # Keep the tracker and redirect requests for the missing responder.
            route_map = dict(_BASE_ROUTE)
            route_map.update(self.reroute)
            retained = [n for n in _RESPONDERS if n != self.drop_node]
            g.add_node("state_tracker", node_fns["state_tracker"])
            for n in retained:
                g.add_node(n, node_fns[n])
            g.add_edge(START, "state_tracker")
            g.add_conditional_edges("state_tracker", self._route, route_map)
            for n in retained:
                g.add_edge(n, END)
        return g.compile()
