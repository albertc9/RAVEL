from dataclasses import FrozenInstanceError

import pytest

from ravel_hls.generations import builtin_generation


def test_aria_generation_declares_its_complete_builtin_extension_boundary() -> None:
    generation = builtin_generation("aria", "1.7.0")

    assert generation.identity == {"id": "aria", "version": "1.7.0"}
    assert [component.id for component in generation.operation_extractors] == [
        "input",
        "repack",
        "conv2d",
        "relu",
        "max_pool2d",
        "reshape",
        "dense",
    ]
    assert [matcher.id for matcher in generation.family_matchers] == [
        "hgq-conv-pool-dense"
    ]
    assert [strategy.id for strategy in generation.strategies] == [
        "aria-wide-stream",
        "phara",
    ]
    assert generation.strategies[0].version == 2
    assert generation.resolver.id == "aria-explicit-pd"
    assert generation.resolver.version == 2
    assert [item.id for item in generation.passes] == [
        "pack-temporal-input",
        "fuse-repack-into-first-conv",
        "propagate-wide-relu-stream",
        "specialize-nonoverlapping-maxpool",
        "stream-flatten-into-dense",
        "bind-shallow-internal-fifos",
        "elide-dataflow-start-propagation",
        "fuse-pool-aligned-conv-relu-maxpool",
        "preserve-phara-dataflow-start-propagation",
    ]
    assert [(item.backend, item.io_type) for item in generation.backends] == [
        ("Vitis", "io_stream")
    ]
    assert generation.backends[0].renderer_version == 3
    assert generation.passes[1].version == 2


def test_released_generations_of_the_current_manifest_schema_stay_refreshable() -> None:
    assert builtin_generation("aria", "1.9.0").identity == {"id": "aria", "version": "1.9.0"}


def test_builtin_generation_registry_is_immutable_and_closed() -> None:
    generation = builtin_generation("aria", "1.7.0")

    with pytest.raises(FrozenInstanceError):
        generation.version = "next"
    with pytest.raises(LookupError, match="unknown RAVEL generation"):
        builtin_generation("aria", "9.9.9")


def test_ambiguous_family_matches_return_structured_findings_without_priority():
    from dataclasses import replace
    from ravel_hls.generations.registry import FamilyMatcherDefinition

    def first(facts, provenance):
        return {"id": "first", "version": 1}, {"status": "applicable", "findings": []}

    def second(facts, provenance):
        return {"id": "second", "version": 1}, {"status": "applicable", "findings": []}

    matchers = (FamilyMatcherDefinition("first", 1, first), FamilyMatcherDefinition("second", 1, second))
    generation = builtin_generation("aria", "1.7.0")
    forward = replace(generation, family_matchers=matchers).match_model_family({}, {})
    backward = replace(generation, family_matchers=matchers[::-1]).match_model_family({}, {})

    assert forward == backward
    family, applicability = forward
    assert family is None
    assert applicability["status"] == "ambiguous"
    assert applicability["findings"][0]["code"] == "family.ambiguous"
