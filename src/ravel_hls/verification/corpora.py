"""Deterministic model-derived integer-code corpora with additive caller data."""

from dataclasses import dataclass
import hashlib
from math import prod
from typing import Any, Mapping

import numpy as np

from ..exceptions import ConfigurationError
from .equivalence import prepare_stimuli, _numeric_contract_codes


# How the input type of the core rounds a value given in units of its last bit.
_ROUNDING = {"RND": lambda values: np.floor(values + 0.5), "RND_CONV": np.rint, "TRN": np.floor}


@dataclass(frozen=True)
class Corpus:
    name: str
    inputs: np.ndarray
    record: dict[str, Any]


def _code_range(numeric: Mapping[str, Any]) -> tuple[int, int]:
    limit = (1 << (numeric["width"] - int(numeric["signed"]))) - 1
    return -limit if numeric["signed"] and numeric["saturation"] == "SAT_SYM" else (-(limit + 1) if numeric["signed"] else 0), limit


def _codes_in(values: np.ndarray, numeric: Mapping[str, Any]) -> np.ndarray:
    """The integer codes of `values` in a fixed-point type, with its rounding and overflow modes."""
    if numeric["rounding"] not in _ROUNDING:
        raise ConfigurationError("Unsupported input quantization contract for verification")
    lower, limit = _code_range(numeric)
    rounded = _ROUNDING[numeric["rounding"]](values.astype(np.float64) * 2 ** (numeric["width"] - numeric["integer"]))
    if numeric["saturation"] in {"SAT", "SAT_SYM"}:
        rounded = np.clip(rounded, lower, limit)
    elif numeric["saturation"] == "WRAP":
        rounded = (rounded - lower) % (limit - lower + 1) + lower
    else:
        raise ConfigurationError("Unsupported input quantization contract for verification")
    return rounded.astype(np.int64)


def quantize(values: np.ndarray, numeric: Mapping[str, Any]) -> np.ndarray:
    """The values a fixed-point type holds after `values` are assigned to it."""
    return _codes_in(values, numeric).astype(np.float64) / 2 ** (numeric["width"] - numeric["integer"])


def prepare_corpora(config: Mapping[str, Any], supplied: Any, facts: Mapping[str, Any],
                    core_input: Mapping[str, Any] | None = None) -> tuple[Corpus, ...]:
    """Always generate numeric-contract-v2; normalize each supplied input once.

    The inputs are values of the core input type, which is the type of the
    model's first quantizer unless `core_input` states another one.
    """
    tensor = facts["operations"][0]["outputs"][0]
    if core_input is not None:
        tensor = {**tensor, "numeric_type": dict(core_input)}
    numeric = tensor["numeric_type"]
    shape = tuple(tensor["shape"])
    initial, patterns = _numeric_contract_codes(max(16, config["Verification"].get("Samples", 32)), shape, numeric, config["Verification"].get("Seed", 0))
    scale = 2 ** (numeric["width"] - numeric["integer"])
    codes = [item.copy() for item in initial]
    lower, limit = _code_range(numeric)
    rows = {0, shape[0] - 1}
    receptive_field, jump = 1, 1
    for operation in facts["operations"]:
        kind = operation["kind"]
        if kind not in {"conv2d", "max_pool2d"}:
            continue
        attr = operation["attributes"]
        kernel = attr["filt_height" if kind == "conv2d" else "pool_height"]
        receptive_field += (kernel - 1) * jump
        jump *= attr["stride_height"]
        rows.update((receptive_field - 1, receptive_field, jump - 1, jump,
                     (attr["out_height"] - 1) * jump + receptive_field - 1))
    row_size = prod(shape[1:])
    for row in sorted(row for row in rows if 0 <= row < shape[0]):
        for offset in sorted({0, row_size - 1}):
            vector = np.zeros(shape, dtype=np.int64)
            vector.reshape(-1)[row * row_size + offset] = limit
            codes.append(vector)
            patterns.append(f"receptive_boundary_row_{row}_lane_{offset}")
    for value, label in ((1, "positive_lsb"), (-1 if numeric["signed"] else 0, "negative_lsb")):
        codes.append(np.full(shape, value, dtype=np.int64))
        patterns.append(label)
    fractional = numeric["width"] - numeric["integer"]
    transition_codes = {lower, lower + 1, limit - 1, limit}
    for operation in facts["operations"]:
        for output in operation["outputs"]:
            precision = output["numeric_type"]
            delta = abs(fractional - (precision["width"] - precision["integer"]))
            half_step = 1 << min(max(delta - 1, 0), numeric["width"] - 1)
            for polarity in (-1, 1) if numeric["signed"] else (1,):
                transition_codes.update(polarity * half_step + offset for offset in (-1, 0, 1))
    for code in sorted(value for value in transition_codes if lower <= value <= limit):
        codes.append(np.full(shape, code, dtype=np.int64))
        patterns.append(f"quantization_neighbor_code_{code}")
    ordered = np.arange(prod(shape), dtype=np.int64).reshape(shape)
    codes.append(ordered % (limit - lower + 1) + lower)
    patterns.append("feature_channel_order")
    builtin_codes = np.clip(np.stack(codes), lower, limit)
    builtin = builtin_codes.astype(np.float64) / scale
    builtin_record = _record(builtin, builtin_codes, numeric, "numeric_contract")
    builtin_record.update(recipe={"id": "numeric-contract", "version": 2},
                          seed=config["Verification"].get("Seed", 0), patterns=patterns)
    result = [Corpus("built_in", builtin, builtin_record)]
    if supplied is not None:
        inputs, supplied_record = prepare_stimuli(config, supplied, tensor)
        if not np.all(np.isfinite(inputs)):
            raise ConfigurationError("verification_inputs must contain finite numeric values")
        supplied_codes = _codes_in(inputs, numeric)
        normalized = supplied_codes.astype(np.float64) / scale
        record = _record(normalized, supplied_codes, numeric, "supplied")
        record["supplied_content_sha256"] = supplied_record["content_sha256"]
        result.append(Corpus("supplied", normalized, record))
    return tuple(result)


def _record(inputs, codes, numeric, kind):
    return {"kind": kind, "shape": list(inputs.shape), "dtype": str(inputs.dtype),
            "sample_count": len(inputs), "input_numeric_type": dict(numeric),
            "content_sha256": hashlib.sha256(inputs.tobytes(order="C")).hexdigest(),
            "integer_code_sha256": hashlib.sha256(codes.astype("<i8").tobytes(order="C")).hexdigest()}
