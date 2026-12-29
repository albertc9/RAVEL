"""Immutable evidence for analytical implementation selection."""

from dataclasses import dataclass, field
import hashlib
import json

from .chain import ChainPlan
from .calibration import WINDOW_COST_PROFILE, CONSTANT_MATRIX_COST_PROFILE
from .resources import ResourceEstimate, rejection_reasons

SEARCH_CANDIDATE_LIMIT = 64
SEARCH_POLICY = {"id": "aria-stream-search", "version": 3}
NATIVE_BLOCK = "hls4ml-temporal-block"


def search_candidate_limit(block_count: int) -> int:
    """Bound complete-chain enumeration by the number of downstream blocks."""
    return SEARCH_CANDIDATE_LIMIT ** max(1, block_count - 1)


def plan_identity(plan: ChainPlan) -> str:
    payload = {
        "stages": [stage.to_dict() for stage in plan.stages],
        "bridges": [bridge.to_dict() for bridge in plan.bridges],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class SearchReport:
    """Candidate decisions, separate from source-bound vendor qualification."""

    candidates: tuple[ChainPlan, ...]
    selected: ChainPlan
    complete: bool = True
    resources: tuple[ResourceEstimate, ...] = ()
    constraints: dict = field(default_factory=dict)
    generated: int = 0
    evaluated: int = 0
    bound_reasons: tuple[str, ...] = ()
    target_ii: int | None = None
    limit: int = SEARCH_CANDIDATE_LIMIT

    @property
    def warnings(self) -> list[dict]:
        """What the user has to know about the selected plan before relying on its estimate."""
        warnings = []
        if self.selected.extrapolated:
            stages = {}
            for stage in self.selected.stages:
                for item in stage.outside:
                    stages.setdefault(str(item), []).append(stage.operation_ids[0])
            facts = "; ".join(f"{fact} in {', '.join(operations)}" for fact, operations in stages.items())
            warnings.append({"code": "estimate.extrapolated", "message":
                             f"The predicted interval and resources extrapolate the measurements: {facts}. "
                             "Confirm them with HLS synthesis"})
        native = [stage.operation_ids[0] for stage in self.selected.stages if stage.id == NATIVE_BLOCK]
        if native and self.constraints.get("part") and self.constraints.get("clock_period_ns") is not None:
            unavoidable = [operation for operation in native
                           if all(stage.id == NATIVE_BLOCK for plan in self.candidates
                                  for stage in plan.stages if stage.operation_ids[0] == operation)]
            reason = (f"no specialized stage implements {', '.join(unavoidable)}" if unavoidable
                      else "no plan with specialized stages fits the resource limits")
            warnings.append({"code": "plan.native_convolution", "operation_ids": native, "message":
                             f"Native hls4ml stages remain for {', '.join(native)}, because {reason}. "
                             "They can be much slower than their estimated lower bound"})
        return warnings

    def to_dict(self) -> dict:
        def exclusions(plan, resource):
            reasons = rejection_reasons(resource, self.constraints) if self.constraints else []
            if any((stage.implementation or stage.arithmetic) and not stage.predicted for stage in plan.stages):
                reasons.append("cost.outside_calibrated_coverage")
            return reasons

        extrapolated = self.selected.extrapolated
        calibrated = not extrapolated and any(stage.confidence == "calibrated" for stage in self.selected.stages)
        selection_reason = "no-feasible-plan"
        if self.selected.stages:
            selection_reason = ("extrapolated-predicted-frame-interval" if extrapolated
                                else "calibrated-predicted-frame-interval" if calibrated
                                else "retain-incumbent-without-calibrated-coverage")
        target_status = "not-requested"
        if self.target_ii is not None:
            target_status = "unqualified"
            if self.selected.stages and self.selected.predicted:
                met = self.selected.cost.cycles <= self.target_ii
                target_status = f"{'extrapolated' if extrapolated else 'predicted'}-{'met' if met else 'unmet'}"
                selection_reason = "lowest-lut-within-ii-target" if met else "best-effort-ii-target-unmet"
        return {
            "policy": dict(SEARCH_POLICY),
            "mode": "analytical",
            "target": {"ii_cycles": self.target_ii, "status": target_status},
            "status": "complete" if self.complete else "incomplete",
            "candidate_count": len(self.candidates),
            "exploration": {"generated": self.generated, "evaluated": self.evaluated,
                            "limit": self.limit, "bound_reasons": list(self.bound_reasons)},
            "optimality": "within-enumerated-calibrated-domain" if self.complete and calibrated else "not-claimed",
            "selected_candidate": plan_identity(self.selected) if self.selected.stages else None,
            "constraints": self.constraints,
            "performance_qualification": "not_run",
            "selection_reason": selection_reason,
            **({"warnings": self.warnings} if self.warnings else {}),
            "candidates": [
                {
                    "id": plan_identity(plan),
                    "strategies": [stage.id for stage in plan.stages],
                    "arithmetic": [{key: value for key, value in stage.arithmetic.to_dict().items() if key != "graph"}
                                   for stage in plan.stages if stage.arithmetic],
                    "arithmetic_schedule": next((stage.arithmetic_schedule.to_dict() for stage in plan.stages
                                                 if stage.arithmetic_schedule), None),
                    "predicted_frame_cycles": plan.cost.cycles,
                    "resources": resource.to_dict(),
                    "rejection_reasons": exclusions(plan, resource),
                    "selectable": not exclusions(plan, resource),
                    "schedule": next((stage.implementation.to_dict() for stage in plan.stages
                                      if stage.implementation is not None), None),
                    "confidence": (
                        "uncalibrated" if not plan.predicted
                        else "extrapolated" if plan.extrapolated
                        else "calibrated" if any(stage.confidence == "calibrated" for stage in plan.stages)
                        else "analytical"
                    ),
                    "calibration_profile": (CONSTANT_MATRIX_COST_PROFILE if any(s.arithmetic for s in plan.stages)
                                            else WINDOW_COST_PROFILE).to_dict() if any(
                        stage.confidence in ("calibrated", "extrapolated") for stage in plan.stages) else None,
                }
                for plan, resource in zip(self.candidates, self.resources or (ResourceEstimate(),) * len(self.candidates))
            ],
        }
