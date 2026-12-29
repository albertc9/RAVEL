"""Resolve immutable frontend facts through capability and plan services."""
from ..analysis.phara import CURRENT_SHARING, SharingPolicy, analyze_direct_parameters, analyze_hybrid_parameters
from ..domain.graph import GraphFacts
from ..domain.temporal import recognize_temporal_chain, support_findings
from ..profiles.aria.plan import build_implementation_plan
from ..planning.temporal import plan_temporal_chain
from ..compatibility.legacy_design import _input_conversion, _parameter_bindings, _predicted_interface, _rendering_contract
from ..manifest import canonical_sha256
from .calibration import WINDOW_COST_PROFILE, CONSTANT_MATRIX_COST_PROFILE
from .search import SEARCH_POLICY
from .replay import replay_design

def resolve_model_design(generation, facts: GraphFacts, frontend_provenance, choices, parameter_payload, native, dense_facts, hls=None, recorded_design=None):
    model_facts = facts.to_dict()
    model_family, applicability = generation.match_model_family(
        model_facts, frontend_provenance
    )

    resolved_design = None
    recognition = recognize_temporal_chain(facts)
    outside_release = support_findings(recognition.chain) if model_family is not None else ()
    if model_family is not None and not outside_release:
        plan = build_implementation_plan(choices, {**model_facts, **dense_facts})
        strategy = generation.strategy(
            "phara" if "phara" in plan else "aria-wide-stream",
            1 if "phara" in plan else 2,
        )
        strategy_findings = strategy.evaluate(
            model_facts["operations"], choices, plan
        )
        if strategy_findings:
            applicability = {
                "status": "unsupported",
                "findings": strategy_findings,
            }
        else:
            rendering = _rendering_contract(native, plan)
            conversion = _input_conversion(model_facts, plan, rendering, (hls or {}).get("InputPrecision"))
            if conversion is not None:
                rendering["input_conversion"] = conversion
            interface = _predicted_interface(model_facts, plan, conversion)
            coefficient_realization = None
            if "phara" in plan:
                coefficient_realization = (
                    analyze_hybrid_parameters(
                        model_facts,
                        parameter_payload,
                        sharing=SharingPolicy.recorded(recorded_design["coefficient_realization"]) if recorded_design else CURRENT_SHARING,
                        accumulator_numeric=native["conv2d_0"]["accumulator_numeric"],
                    )
                    if plan["phara"]["realization"] == "hybrid"
                    else analyze_direct_parameters(
                        model_facts,
                        parameter_payload,
                        accumulator_numeric=native["conv2d_0"]["accumulator_numeric"],
                    )
                )
            resolved_design = generation.resolver.resolve(
                model_facts=model_facts,
                implementation_plan=plan,
                interfaces=interface,
                parameter_bindings=_parameter_bindings(
                    model_facts, parameter_payload
                ),
                rendering=rendering,
                coefficient_realization=coefficient_realization,
            )
    multi_report = {}
    if recorded_design is not None and resolved_design is not None:
        return model_family, applicability, replay_design(
            recorded_design, resolved_design, generation, chain=recognition.chain,
            parameters=parameter_payload, native=native), multi_report
    if model_family is not None and model_family["id"] == "hgq-temporal-block-chain":
        multi_report["recognition"] = recognition.chain.to_dict()
        if outside_release:
            applicability = {"status": "unsupported", "findings": [item.to_dict() for item in outside_release]}
        elif resolved_design is not None:
            search = plan_temporal_chain(
                recognition.chain, temporal_packing=plan["temporal_pack"],
                dense_parallelism=plan["dense_parallelism"], input_strategy=strategy.id,
                input_cycles=plan.get("phara", {}).get("stage_cycles", {}).get("fused_region", plan["input_words_per_inference"]),
                dense_cycles=plan["dense_steps"], strategies=generation.stage_strategies,
                part=(hls or {}).get("Part"), clock_period=(hls or {}).get("ClockPeriod"),
                resource_limits=choices.get("ResourceLimits"),
                target_ii=choices.get("TargetII"),
                parameters=parameter_payload, native=native,
                bridges=generation.bridge_strategies, resolver=generation.chain_resolver,
            )
            composed = search.selected
            multi_report["optimization_search"] = search.to_dict()
            if composed.findings:
                resolved_design = None
                applicability = {"status": "unsupported", "findings": [item.to_dict() for item in composed.findings]}
            else:
                if composed.stages[0].arithmetic:
                    resolved_design["coefficient_realization"] = composed.stages[0].arithmetic.to_dict()
                resolved_design.update(
                    optimization_search=search.to_dict(),
                    model_family=model_family, strategy={"id": "aria-composed", "version": 1},
                    resolver={"id": generation.chain_resolver.id, "version": generation.chain_resolver.version},
                    components={"stage_strategies": [entry.to_dict() for entry in generation.stage_strategies],
                                "bridge_strategies": [{"id": entry.id, "version": entry.version} for entry in generation.bridge_strategies],
                                "cost_policy": {**SEARCH_POLICY,
                                                "calibration_profile": (CONSTANT_MATRIX_COST_PROFILE if any(
                                                    stage.arithmetic for stage in composed.stages) else WINDOW_COST_PROFILE).to_dict()}},
                    semantic_stages=[{"kind": "temporal-block", "operation_ids": [operation.id for operation in block.operations],
                                      "dropped_pool_rows": block.dropped_pool_rows,
                                      "dead_row_elimination": False, "logical_axes": ["temporal", "feature", "channel"]} for block in recognition.chain.blocks] + [
                        {"kind": "layout-view", "operation_ids": [recognition.chain.layout.operation.id], **recognition.chain.layout.to_dict()},
                        {"kind": "dense-head", "operation_ids": [recognition.chain.head.id],
                         "weight_axes": ["flattened_feature", "output"], "feature_order": "C"}] + (
                        [{"kind": "dense-tail", "operation_ids": [operation.id for operation in recognition.chain.tail]}]
                        if recognition.chain.tail else []),
                    streaming={"fifo_depth_words": 4, "liveness_proof": {"id": "linear-blocking-chain", "version": 1,
                               "assumptions": ["eventual-input", "eventual-output-ready"], "argument": "finite matched token counts, positive FIFO capacity, no feedback edges"}},
                    control={"protocol": "ap_ctrl_hs", "reset": {"level": "active-low", "scope": "all-registers", "abort": "discard-in-flight"}},
                    stages=[item.to_dict() for item in composed.stages],
                    bridges=[item.to_dict() for item in composed.bridges],
                    delegation={"hls4ml_version": "1.2.0", "policy": "native-latency-v1",
                                "settings": {"Strategy": "Latency", "ReuseFactor": 1}},
                    warnings=[{"code": "estimate.uncalibrated_native", "message": "Native stage estimates are analytical lower bounds; vendor measurements are required"},
                              *search.warnings],
                )
                resolved_design["rendering"]["native_operations"] = native
                if recognition.chain.tail:
                    resolved_design["rendering"]["output_operation"] = recognition.chain.tail[-1].id
                from ..rendering.vitis.reports import report_bindings
                resolved_design["report_bindings"] = report_bindings(resolved_design)
                resolved_design["rendering"]["dense_filter_lanes"] = recognition.chain.layout.input.shape[-1]
                resolved_design["resolved_design_sha256"] = canonical_sha256({key: value for key, value in resolved_design.items() if key != "resolved_design_sha256"})
    if choices.get("ResourceLimits") and model_family and model_family["id"] != "hgq-temporal-block-chain":
        resolved_design = None
        applicability = {"status": "unsupported", "findings": [{
            "code": "search.resource_limits.unavailable", "severity": "error", "operation_id": None,
            "message": "Resource-constrained search is currently available for two-block plans; single-block resource estimates are uncalibrated",
        }]}
    return model_family, applicability, resolved_design, multi_report
