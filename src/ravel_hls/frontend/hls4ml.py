"""The only adapter allowed to load Keras or mutate hls4ml conversion state."""
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
from threading import RLock
from typing import Any
from ..compatibility.legacy_frontend import _normalize_singleton_channel_input
from ..exceptions import CompatibilityError, RavelError
from .provenance import _frontend_provenance
_HLS4ML_CONVERSION_LOCK = RLock()

@contextmanager
def _homogeneous_stream_quantizer_compatibility():
    from hls4ml.backends.fpga.passes.hgq_proxy_model import (
        ProcessFixedPointQuantizerLayer,
    )
    from hls4ml.model.optimizer.passes.bit_exact import (
        get_input_layers,
        get_output_layers,
    )
    from hls4ml.model.optimizer.passes.hgq_proxy_model import (
        FuseFixedPointQuantizer,
    )
    from hls4ml.model.layers import Reshape, Transpose
    from hls4ml.model.types import FixedPrecisionType

    original_transform = ProcessFixedPointQuantizerLayer.transform
    original_propagate = FuseFixedPointQuantizer.propagate
    findings: list[dict[str, Any]] = []

    def propagate(pass_instance, node, precision):
        # A second quantizer replaces the type set by the first one, which is
        # exact only when both are the same. Layout nodes pass the type on.
        if (
            node.attributes.get("_result_t_propagated", False)
            and not isinstance(node, (Reshape, Transpose))
            and node.get_output_variable().type.precision != precision
        ):
            findings.append(_numeric_finding(
                "consecutive_quantizers", node.name,
                f"Two different quantizers follow {node.name} without an operation between them; "
                "use one of them, or give both the same type"))
        return original_propagate(pass_instance, node, precision)

    def transform(pass_instance, graph, node):
        if (
            graph.config.config["IOType"] != "io_stream"
            or not node.get_attr("fusible", False)
        ):
            return original_transform(pass_instance, graph, node)
        input_layer = get_input_layers(node)[0]
        if len(get_output_layers(input_layer)) != 1:
            return original_transform(pass_instance, graph, node)
        output_precision = node.get_output_variable().type.precision
        precision = FixedPrecisionType(
            output_precision.width,
            output_precision.integer,
            output_precision.signed,
            node.RND,
            node.SAT,
        )
        FuseFixedPointQuantizer().propagate(input_layer, precision)
        graph.remove_node(node)
        return True

    with _HLS4ML_CONVERSION_LOCK:
        ProcessFixedPointQuantizerLayer.transform = transform
        FuseFixedPointQuantizer.propagate = propagate
        try:
            yield findings
        finally:
            ProcessFixedPointQuantizerLayer.transform = original_transform
            FuseFixedPointQuantizer.propagate = original_propagate

def _normalize_plain_relu_layers(model: Any) -> Any:
    """Express a plain Keras ReLU layer as a ReLU activation.

    The pinned hls4ml converts a standalone ReLU layer as a thresholded ReLU
    whose zero threshold gets a degenerate fixed-point type; its C model then
    passes negative values. An Activation("relu") layer converts correctly and
    computes the same function.
    """
    def plain(layer):
        return (type(layer).__name__ == "ReLU" and type(layer).__module__.startswith("keras")
                and not getattr(layer, "negative_slope", 0) and not getattr(layer, "threshold", 0)
                and getattr(layer, "max_value", None) is None)

    if not any(plain(layer) for layer in getattr(model, "layers", ())):
        return model
    import keras

    return keras.models.clone_model(
        model, clone_function=lambda layer: keras.layers.Activation("relu", name=layer.name) if plain(layer) else layer)


def _normalize_grouped_convolutions(model: Any) -> Any:
    """Express a grouped HGQ2 convolution as an ordinary one with a block-diagonal kernel.

    The pinned hls4ml does not convert `groups > 1`. A filter of a grouped
    convolution reads only the channels of its group; the same function is an
    ordinary convolution whose kernel is zero outside those channels. Zero
    stays zero under the kernel quantizer, and every other variable is copied.
    A layer whose variables do not map one to one is left for the unsupported
    finding.
    """
    grouped = [layer for layer in getattr(model, "layers", ())
               if type(layer).__name__ == "QConv2D" and type(layer).__module__.startswith("hgq.layers")
               and isinstance(getattr(layer, "groups", 1), int) and layer.groups != 1]
    if not grouped:
        return model
    import keras

    replacements = {id(layer): _block_diagonal_convolution(layer) for layer in grouped}
    if any(replacement is None for replacement in replacements.values()):
        return model
    return keras.models.clone_model(model, clone_function=lambda layer: replacements.get(id(layer), layer))


def _block_diagonal_convolution(layer: Any) -> Any | None:
    import keras
    import numpy as np

    config = layer.get_config()
    groups, filters = int(config["groups"]), int(config["filters"])
    kernel = np.asarray(keras.ops.convert_to_numpy(layer._kernel))
    group_channels = kernel.shape[2]
    channels = group_channels * groups
    if filters % groups or kernel.shape[3] != filters:
        return None
    replacement = type(layer).from_config({**config, "groups": 1})
    replacement.build(tuple(layer.input.shape))
    expanded = np.zeros((*kernel.shape[:2], channels, filters), kernel.dtype)
    group_filters = filters // groups
    for group in range(groups):
        columns = slice(group * group_filters, (group + 1) * group_filters)
        expanded[:, :, group * group_channels:(group + 1) * group_channels, columns] = kernel[:, :, :, columns]
    # Quantizer sublayers carry generated names; a variable is identified by
    # the quantizer that owns it and by its own name.
    def role(variable):
        parts = variable.path.split("/")
        return (parts[1] if len(parts) > 2 else None, parts[-1])

    sources = {role(variable): variable for variable in layer.weights}
    if len(sources) != len(layer.weights):
        return None
    for variable in replacement.weights:
        if variable is replacement._kernel:
            variable.assign(expanded)
            continue
        source = sources.get(role(variable))
        if source is None or tuple(source.shape) != tuple(variable.shape):
            return None
        variable.assign(source)
    return replacement


def _require_convertible_operations(model: Any) -> None:
    """Report source operations the pinned hls4ml cannot convert, before it fails."""
    findings = [
        {"code": "frontend.operation.grouped_convolution", "severity": "error", "operation_id": None,
         "source_layer": layer.name,
         "message": "Grouped convolution is not converted by the pinned hls4ml; "
                    "export it as an ordinary convolution with a block-diagonal kernel"}
        for layer in getattr(model, "layers", ())
        if isinstance(getattr(layer, "groups", 1), int) and getattr(layer, "groups", 1) != 1
    ]
    _raise_findings(findings)


def _raise_findings(findings: list[dict[str, Any]]) -> None:
    if findings:
        raise CompatibilityError("; ".join(finding["message"] for finding in findings), findings=findings)


def _numeric_finding(code: str, layer: str, message: str) -> dict[str, Any]:
    return {"code": f"frontend.numeric.{code}", "severity": "error", "operation_id": None,
            "source_layer": layer, "message": message}


def _quantizers(layer: Any) -> list[tuple[str, Any]]:
    """Return the HGQ2 quantizers of a layer with the value each one applies to."""
    if type(layer).__module__.startswith("hgq.quantizer"):
        return [("activation", layer)]
    if not type(layer).__module__.startswith("hgq.layers"):
        return []
    named = (("input", "_iq"), ("output", "_oq"), ("weight", "_kq"), ("bias", "_bq"))
    return [(role, quantizer) for role, attribute in named
            if hasattr(quantizer := getattr(layer, attribute, None), "quantizer")]


def _require_convertible_quantizers(model: Any) -> None:
    """Report quantizers that have no equivalent in a stream project of the pinned hls4ml.

    Rounding, overflow, sign and parameterization become part of the converted
    types. A weight may have its own width; a stream carries one type for all
    elements of a tensor.
    """
    import numpy as np

    findings = []
    for layer in getattr(model, "layers", ()):
        for role, quantizer in _quantizers(layer):
            widths = getattr(quantizer.quantizer, "kif", None)
            if widths is None or quantizer.scaler is not None or quantizer.affine is not None:
                findings.append(_numeric_finding(
                    "unsupported_quantizer", layer.name,
                    f"The {role} quantizer of layer {layer.name} is not a plain fixed-point quantizer"))
            elif role not in ("weight", "bias") and any(np.unique(np.asarray(item)).size != 1 for item in widths):
                findings.append(_numeric_finding(
                    "per_element_quantizer", layer.name,
                    f"The {role} quantizer of layer {layer.name} has different widths for elements of one tensor; "
                    "a stream project needs one width per tensor (heterogeneous_axis=())"))
    _raise_findings(findings)


def convert_model(model, hls_values):
    backend = hls_values.get("Backend", "Vitis")
    io_type = hls_values.get("IOType", "io_stream")
    import hls4ml

    normalized_model = model
    if isinstance(model, (str, os.PathLike)):
        import keras
        from hgq.layers import QConv2D, QDense

        model_path = Path(model)
        if not model_path.is_file():
            raise CompatibilityError(f"Keras model file does not exist: {model_path}")
        normalized_model = keras.models.load_model(
            model_path,
            custom_objects={"QConv2D": QConv2D, "QDense": QDense},
        )
    normalized_model = _normalize_singleton_channel_input(normalized_model)
    normalized_model = _normalize_plain_relu_layers(normalized_model)
    normalized_model = _normalize_grouped_convolutions(normalized_model)
    _require_convertible_operations(normalized_model)
    _require_convertible_quantizers(normalized_model)

    frontend_provenance = _frontend_provenance(normalized_model)

    try:
        hls_config = hls4ml.utils.config_from_keras_model(
            normalized_model, granularity="name", backend=backend
        )
        hls_config["Model"].update({"Strategy": "Latency", "ReuseFactor": 1})
        conversion: dict[str, Any] = {
            "model": normalized_model,
            "output_dir": str(Path.cwd() / "ravel_analysis"),
            "project_name": "ravel_analysis",
            "hls_config": hls_config,
            "backend": backend,
            "io_type": io_type,
        }
        if hls_values.get("Part") is not None:
            conversion["part"] = hls_values["Part"]
        if hls_values.get("ClockPeriod") is not None:
            conversion["clock_period"] = hls_values["ClockPeriod"]
        with _homogeneous_stream_quantizer_compatibility() as findings:
            graph = hls4ml.converters.convert_from_keras_model(**conversion)
        _raise_findings(findings)
    except RavelError:
        raise
    except Exception as error:
        # The compiler owns generic conversion; its refusal is a compatibility
        # result, not an internal failure.
        message = f"hls4ml could not convert the model: {error}"
        raise CompatibilityError(message, findings=[{
            "code": "frontend.conversion.hls4ml", "severity": "error", "operation_id": None,
            "message": message}]) from error
    return graph, normalized_model, frontend_provenance
