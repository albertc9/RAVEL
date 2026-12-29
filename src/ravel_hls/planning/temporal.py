"""Enumerate typed capabilities and resolve the complete temporal chain."""

from ..domain.temporal import TemporalChain, Finding
from .chain import ChainPlan, Cost, TEMPORAL_RESOLVER
from .calibration import WINDOW_COST_PROFILE
from dataclasses import replace
from heapq import heappop, heappush
from math import prod
from .arithmetic import constant_arithmetic, dense_operands
from .bridges import LOSSLESS_BRIDGES
from .windows import finished_values
from .strategies import StageContext, StageRequest, TEMPORAL_STRATEGIES
from .search import SearchReport, plan_identity, search_candidate_limit
from .resources import constraint_report, estimate_resources, rejection_reasons


def bounded_combinations(domains, limit):
    """Traverse the ordered product with at most limit expansions."""
    domains = tuple(tuple(sorted(domain, key=lambda c: (
        c.arithmetic is not None, c.implementation is not None, c.identity))) for domain in domains)
    def entry(indices):
        values = tuple(domain[index] for domain, index in zip(domains, indices))
        key = (sum(c.arithmetic is not None for c in values),
               sum(c.implementation is not None for c in values), tuple(c.identity for c in values))
        return key, indices, values
    initial = (0,) * len(domains)
    frontier, seen = [entry(initial)], {initial}
    for _ in range(limit):
        if not frontier:
            break
        _, indices, values = heappop(frontier)
        yield values
        for axis, domain in enumerate(domains):
            following = (*indices[:axis], indices[axis] + 1, *indices[axis + 1:])
            if following[axis] < len(domain) and following not in seen:
                seen.add(following)
                heappush(frontier, entry(following))


def plan_temporal_chain(chain: TemporalChain, *, temporal_packing: int,
                        dense_parallelism: int, input_strategy: str,
                        input_cycles: int, dense_cycles: int,
                        part=None, clock_period=None, resource_limits=None, target_ii=None,
                        parameters=None, native=None,
                        strategies=TEMPORAL_STRATEGIES, bridges=LOSSLESS_BRIDGES, resolver=TEMPORAL_RESOLVER) -> SearchReport:
    arithmetic = tuple((block.convolution.id, constant_arithmetic(
        block, parameters, native, paired=index == 0 and input_strategy == "phara"))
        for index, block in enumerate(chain.blocks))
    context = StageContext(chain.blocks[0].input.id, input_strategy, temporal_packing,
                           dense_parallelism, input_cycles, dense_cycles, part, clock_period, arithmetic,
                           dense_operands(chain, parameters, native),
                           tuple((block.convolution.id, finished_values(block, native)) for block in chain.blocks))
    findings = []
    def candidates(request):
        evaluations = [strategy.evaluate(request) for strategy in sorted(strategies, key=lambda entry: (entry.id, entry.version))]
        result = tuple(candidate for evaluation in evaluations for candidate in evaluation.candidates)
        findings.extend(finding for evaluation in evaluations for finding in evaluation.findings)
        return result
    domains = []
    for block in chain.blocks:
        domain = candidates(StageRequest(block, context))
        if not domain:
            failed = ChainPlan(findings=tuple(findings) or (Finding("planner.no_stage_candidate", "No qualified strategy can implement this temporal block", block.convolution.id),))
            return SearchReport((), failed, target_ii=target_ii)
        domains.append(domain)
    plans = []
    # A head with one candidate stays inside the resolver. A head with several
    # schedules is enumerated here, so that the ranking below can weigh them.
    heads = candidates(StageRequest(chain.head, context, layout=chain.layout))
    enumerated_head = len(heads) > 1
    if enumerated_head:
        domains.append(heads)
    # Always evaluate the legal incumbent before bounded alternatives. Bounds
    # never authorize selecting an illegal or unpredicted replacement.
    generated = prod(len(domain) for domain in domains)
    limit = search_candidate_limit(len(chain.blocks) + enumerated_head)
    explored = tuple(bounded_combinations(domains, limit))
    bound_reasons = ["search.candidate_bound"] if len(explored) < generated else []
    for combination in explored:
        stages = combination[:len(chain.blocks)]
        head = combination[len(chain.blocks):] or heads
        downstream = stages[-1]
        layouts = candidates(StageRequest(chain.layout, context, previous=downstream.output))
        tail = (candidates(StageRequest(chain.tail, context, previous=head[0].output)),) if chain.tail and head else ()
        domain = (*((stage,) for stage in stages), layouts, head, *tail)
        plan = resolver.resolve(domain, bridge_strategies=bridges)
        bound_reasons.extend(finding.code for finding in plan.findings if finding.code.endswith("_bound"))
        if not plan.findings:
            if downstream.confidence in ("calibrated", "extrapolated"):
                cycles = max([stage.cost.cycles + (0 if stage.implementation or stage.arithmetic or stage.dense else 16)
                              for stage in plan.stages]
                             + [WINDOW_COST_PROFILE.bridge_cycles(bridge) for bridge in plan.bridges]) + 1
                plan = replace(plan, cost=Cost(cycles, plan.cost.resource, plan.cost.latency))
            plans.append(plan)
    resources = tuple(estimate_resources(plan, chain) for plan in plans)
    constraints = constraint_report(part, clock_period, resource_limits or {})
    feasible = [plan for plan, estimate in zip(plans, resources) if not rejection_reasons(estimate, constraints)]
    incumbent = next((plan for plan in feasible if not any(stage.implementation for stage in plan.stages)), None)
    predicted = [plan for plan in feasible if plan.predicted]
    estimates = {plan.identity: estimate for plan, estimate in zip(plans, resources)}
    def ranking(plan):
        # A measured plan comes before an extrapolated one, unless only the
        # extrapolated one meets the requested interval.
        estimate = estimates[plan.identity]
        normalized = sum(value / constraints["resource_limits"].get(name, 1)
                         for name, value in estimate.values.items() if value is not None)
        if target_ii is not None and plan.cost.cycles <= target_ii:
            return 0, plan.extrapolated, estimate.lut if estimate.lut is not None else float("inf"), normalized, plan.cost.cycles, plan_identity(plan)
        return 1, plan.extrapolated, plan.cost.cycles, normalized, plan.cost.latency, plan_identity(plan)
    selected = min(predicted, key=ranking, default=incumbent)
    if selected is None:
        selected = ChainPlan(findings=(*findings, Finding("search.no_feasible_plan", "No selectable plan meets the requested core constraints")))
    bound_reasons.extend(finding.code for finding in findings if finding.code.endswith("_bound"))
    return SearchReport(tuple(plans), selected, complete=not bound_reasons,
                        resources=resources, constraints=constraints,
                        generated=generated, evaluated=len(explored), bound_reasons=tuple(bound_reasons), target_ii=target_ii,
                        limit=limit)
