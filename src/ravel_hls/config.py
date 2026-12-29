"""RAVEL-owned configuration."""

from collections.abc import Iterator, Mapping
from copy import deepcopy
import os
from typing import Any

from .identity import ARIA_VERSION

from .exceptions import ConfigurationError


_AGGRESSIVE_SPECIALIZATION = {
    "TemporalPacking": 8,
    "DenseParallelism": 4,
}
AGGRESSIVE_SPECIALIZATION_POLICY = "aria-aggressive-phara-v1"

_VITIS_STAGE_DEFAULTS = {
    "Reset": True,
    "CSim": False,
    "Synth": True,
    "CoSim": False,
    "Validation": False,
    "Export": False,
    "VSynth": False,
}


def _input_precision(hls: Mapping[str, Any]) -> dict[str, str]:
    """The fixed core input type, as a mapping that is empty when the model's own type is kept."""
    precision = hls.get("InputPrecision")
    if precision is None:
        return {}
    # Imported here so that the command line starts without the numeric packages.
    from .domain.graph import NumericType

    try:
        NumericType.from_cpp(precision)
    except ValueError as error:
        raise ConfigurationError(f"HLS.InputPrecision is not supported: {error}") from error
    return {"InputPrecision": precision}


def _resolve_optimization(values: Any) -> dict[str, Any]:
    if values is None:
        return dict(_AGGRESSIVE_SPECIALIZATION)
    if not isinstance(values, Mapping):
        raise ConfigurationError("Optimization must be a mapping")
    fields = {"TemporalPacking", "DenseParallelism", "ResourceLimits", "TargetII"}
    unknown_fields = sorted(values.keys() - fields)
    if unknown_fields:
        raise ConfigurationError(
            f"Unknown RAVEL configuration field: Optimization.{unknown_fields[0]}"
        )
    resolved = {**_AGGRESSIVE_SPECIALIZATION, **values}
    temporal_packing = resolved["TemporalPacking"]
    dense_parallelism = resolved["DenseParallelism"]
    if temporal_packing not in {2, 4, 8} or isinstance(temporal_packing, bool):
        raise ConfigurationError(
            "Optimization.TemporalPacking must be one of: 2, 4, 8"
        )
    if dense_parallelism not in {1, 2, 4} or isinstance(dense_parallelism, bool):
        raise ConfigurationError(
            "Optimization.DenseParallelism must be one of: 1, 2, 4"
        )
    if (temporal_packing, dense_parallelism) not in {
        (2, 1),
        (2, 2),
        (4, 1),
        (4, 2),
        (8, 4),
    }:
        raise ConfigurationError(
            "Optimization must select P2/D1, P2/D2, P4/D1, P4/D2, or P8/D4"
        )
    limits = resolved.get("ResourceLimits", {})
    if not isinstance(limits, Mapping) or limits.keys() - {"LUT", "FF", "DSP", "BRAM"}:
        raise ConfigurationError("Optimization.ResourceLimits must map LUT, FF, DSP or BRAM to per-core ceilings")
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in limits.values()):
        raise ConfigurationError("Optimization.ResourceLimits values must be nonnegative integers")
    if "TargetII" in resolved:
        target = resolved["TargetII"]
        if not isinstance(target, int) or isinstance(target, bool) or target <= 0:
            raise ConfigurationError("Optimization.TargetII must be a positive integer number of cycles")
    return {
        "TemporalPacking": temporal_packing,
        "DenseParallelism": dense_parallelism,
        **({"ResourceLimits": dict(limits)} if limits else {}),
        **({"TargetII": resolved["TargetII"]} if "TargetII" in resolved else {}),
    }


def validate_public_config(values: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize the unified Aria 1.5 user configuration."""

    unknown_fields = sorted(
        values.keys()
        - {"Project", "HLS", "Optimization", "Verification", "Vitis"}
    )
    if unknown_fields:
        raise ConfigurationError(
            f"Unknown RAVEL configuration field: {unknown_fields[0]}"
        )

    project = values.get("Project", {})
    if not isinstance(project, Mapping):
        raise ConfigurationError("Project must be a mapping")
    unknown_project = sorted(project.keys() - {"ForceReplace"})
    if unknown_project:
        raise ConfigurationError(
            f"Unknown RAVEL configuration field: Project.{unknown_project[0]}"
        )
    force_replace = project.get("ForceReplace", False)
    if not isinstance(force_replace, bool):
        raise ConfigurationError("Project.ForceReplace must be a boolean")

    hls = values.get("HLS")
    if not isinstance(hls, Mapping):
        raise ConfigurationError("HLS must be a mapping")
    unknown_hls = sorted(
        hls.keys() - {"Backend", "IOType", "Part", "ClockPeriod", "InputPrecision"}
    )
    if unknown_hls:
        raise ConfigurationError(
            f"Unknown RAVEL configuration field: HLS.{unknown_hls[0]}"
        )
    backend = hls.get("Backend", "Vitis")
    if backend != "Vitis":
        raise ConfigurationError("HLS.Backend must be Vitis")
    io_type = hls.get("IOType", "io_stream")
    if io_type != "io_stream":
        raise ConfigurationError("HLS.IOType must be io_stream")
    part = hls.get("Part")
    if part is not None and (not isinstance(part, str) or not part):
        raise ConfigurationError("HLS.Part must be a nonempty string or null")
    clock_period = hls.get("ClockPeriod")
    if clock_period is not None and (
        not isinstance(clock_period, (int, float))
        or isinstance(clock_period, bool)
        or clock_period <= 0
    ):
        raise ConfigurationError("HLS.ClockPeriod must be a positive number or null")

    verification = values.get("Verification", {})
    if not isinstance(verification, Mapping):
        raise ConfigurationError("Verification must be a mapping")
    unknown_verification = sorted(
        verification.keys() - {"Mode", "Samples", "Seed"}
    )
    if unknown_verification:
        raise ConfigurationError(
            "Unknown RAVEL configuration field: "
            f"Verification.{unknown_verification[0]}"
        )
    normalized_verification = {"Mode": "auto", **verification}
    if normalized_verification["Mode"] not in {"auto", "required", "disabled"}:
        raise ConfigurationError(
            "Verification.Mode must be one of: auto, required, disabled"
        )
    samples = normalized_verification.get("Samples")
    if samples is not None and (
        not isinstance(samples, int) or isinstance(samples, bool) or samples < 1
    ):
        raise ConfigurationError("Verification.Samples must be a positive integer")
    seed = normalized_verification.get("Seed")
    if seed is not None and (
        not isinstance(seed, int) or isinstance(seed, bool) or seed < 0
    ):
        raise ConfigurationError("Verification.Seed must be a nonnegative integer")

    vitis = values.get("Vitis", {})
    if not isinstance(vitis, Mapping):
        raise ConfigurationError("Vitis must be a mapping")
    unknown_vitis = sorted(vitis.keys() - {"Run", "Stages"})
    if unknown_vitis:
        raise ConfigurationError(
            f"Unknown RAVEL configuration field: Vitis.{unknown_vitis[0]}"
        )
    run_vitis = vitis.get("Run", False)
    if not isinstance(run_vitis, bool):
        raise ConfigurationError("Vitis.Run must be a boolean")
    stages = vitis.get("Stages", {})
    if not isinstance(stages, Mapping):
        raise ConfigurationError("Vitis.Stages must be a mapping")
    unknown_stages = sorted(stages.keys() - _VITIS_STAGE_DEFAULTS.keys())
    if unknown_stages:
        raise ConfigurationError(
            f"Unknown RAVEL configuration field: Vitis.Stages.{unknown_stages[0]}"
        )
    for stage, enabled in stages.items():
        if not isinstance(enabled, bool):
            raise ConfigurationError(f"Vitis.Stages.{stage} must be a boolean")

    return {
        "Project": {"ForceReplace": force_replace},
        "HLS": {
            "Backend": backend,
            "IOType": io_type,
            "Part": part,
            "ClockPeriod": clock_period,
            **_input_precision(hls),
        },
        "Optimization": _resolve_optimization(values.get("Optimization")),
        "Verification": dict(normalized_verification),
        "Vitis": {
            "Run": run_vitis,
            "Stages": {**_VITIS_STAGE_DEFAULTS, **stages},
        },
    }


class RavelConfig(Mapping[str, Any]):
    """Typed, mapping-compatible configuration for a RAVEL run."""

    @classmethod
    def from_yaml(cls, text: str) -> "RavelConfig":
        """Construct a validated configuration from YAML text."""

        import yaml

        try:
            values = yaml.safe_load(text)
        except yaml.YAMLError as error:
            raise ConfigurationError(f"Invalid RAVEL configuration YAML: {error}") from error
        if values is not None and not isinstance(values, Mapping):
            raise ConfigurationError("RAVEL configuration YAML must contain a mapping")
        return cls(values)

    def __init__(self, values: Mapping[str, Any] | None = None) -> None:
        self._data: dict[str, Any] = dict(values or {})
        if self._data.keys() & {"Project", "HLS", "Vitis"}:
            self._init_run_config()
            return
        unknown_fields = sorted(
            self._data.keys() - {"Profile", "Optimization", "Verification"}
        )
        if unknown_fields:
            raise ConfigurationError(
                f"Unknown RAVEL configuration field: {', '.join(unknown_fields)}"
            )
        if "Profile" in self._data and self._data["Profile"] != "aria":
            raise ConfigurationError(f"Profile must be aria for RAVEL Aria {ARIA_VERSION}")
        self._data.setdefault("Profile", "aria")
        self._data["Optimization"] = _resolve_optimization(
            self._data.get("Optimization")
        )
        verification_values = self._data.get("Verification", {})
        if not isinstance(verification_values, Mapping):
            raise ConfigurationError("Verification must be a mapping")
        unknown_verification_fields = sorted(
            verification_values.keys() - {"Mode", "Samples", "Seed"}
        )
        if unknown_verification_fields:
            field = unknown_verification_fields[0]
            raise ConfigurationError(f"Unknown RAVEL configuration field: Verification.{field}")
        verification = {"Mode": "auto"}
        verification.update(verification_values)
        if verification["Mode"] not in {"auto", "required", "disabled"}:
            raise ConfigurationError(
                "Verification.Mode must be one of: auto, required, disabled"
            )
        samples = verification.get("Samples")
        if samples is not None and (
            not isinstance(samples, int) or isinstance(samples, bool) or samples < 1
        ):
            raise ConfigurationError("Verification.Samples must be a positive integer")
        seed = verification.get("Seed")
        if seed is not None and (
            not isinstance(seed, int) or isinstance(seed, bool) or seed < 0
        ):
            raise ConfigurationError("Verification.Seed must be a nonnegative integer")
        self._data["Verification"] = verification

    def _init_run_config(self) -> None:
        unknown_fields = sorted(
            self._data.keys()
            - {"Project", "HLS", "Optimization", "Verification", "Vitis"}
        )
        if unknown_fields:
            raise ConfigurationError(
                f"Unknown RAVEL configuration field: {unknown_fields[0]}"
            )
        project = self._data.get("Project")
        hls = self._data.get("HLS")
        if not isinstance(project, Mapping):
            raise ConfigurationError("Project must be a mapping")
        if not isinstance(hls, Mapping):
            raise ConfigurationError("HLS must be a mapping")
        unknown_project_fields = sorted(
            project.keys() - {"Name", "OutputDir", "ForceReplace"}
        )
        if unknown_project_fields:
            raise ConfigurationError(
                f"Unknown RAVEL configuration field: Project.{unknown_project_fields[0]}"
            )
        for required in ("Name", "OutputDir"):
            if required not in project:
                raise ConfigurationError(f"Project.{required} is required")
        project_name = project["Name"]
        if not isinstance(project_name, str) or not project_name:
            raise ConfigurationError("Project.Name must be a nonempty string")
        output_dir = project["OutputDir"]
        if not isinstance(output_dir, (str, os.PathLike)):
            raise ConfigurationError("Project.OutputDir must be a path")
        force_replace = project.get("ForceReplace", False)
        if not isinstance(force_replace, bool):
            raise ConfigurationError("Project.ForceReplace must be a boolean")
        unknown_hls_fields = sorted(
            hls.keys()
            - {"Backend", "IOType", "Part", "ClockPeriod", "InputPrecision", "Config"}
        )
        if unknown_hls_fields:
            raise ConfigurationError(
                f"Unknown RAVEL configuration field: HLS.{unknown_hls_fields[0]}"
            )
        if "Config" not in hls or not isinstance(hls["Config"], Mapping):
            raise ConfigurationError("HLS.Config must be a mapping")
        backend = hls.get("Backend", "Vitis")
        if backend != "Vitis":
            raise ConfigurationError("HLS.Backend must be Vitis")
        io_type = hls.get("IOType", "io_stream")
        if io_type != "io_stream":
            raise ConfigurationError("HLS.IOType must be io_stream")
        part = hls.get("Part")
        if part is not None and (not isinstance(part, str) or not part):
            raise ConfigurationError("HLS.Part must be a nonempty string or null")
        clock_period = hls.get("ClockPeriod")
        if clock_period is not None and (
            not isinstance(clock_period, (int, float))
            or isinstance(clock_period, bool)
            or clock_period <= 0
        ):
            raise ConfigurationError("HLS.ClockPeriod must be a positive number or null")
        verification = self._data.get("Verification", {})
        if not isinstance(verification, Mapping):
            raise ConfigurationError("Verification must be a mapping")
        unknown_verification_fields = sorted(
            verification.keys() - {"Mode", "Samples", "Seed"}
        )
        if unknown_verification_fields:
            raise ConfigurationError(
                "Unknown RAVEL configuration field: "
                f"Verification.{unknown_verification_fields[0]}"
            )
        normalized_verification = {"Mode": "auto", **verification}
        if normalized_verification["Mode"] not in {"auto", "required", "disabled"}:
            raise ConfigurationError(
                "Verification.Mode must be one of: auto, required, disabled"
            )
        samples = normalized_verification.get("Samples")
        if samples is not None and (
            not isinstance(samples, int) or isinstance(samples, bool) or samples < 1
        ):
            raise ConfigurationError("Verification.Samples must be a positive integer")
        seed = normalized_verification.get("Seed")
        if seed is not None and (
            not isinstance(seed, int) or isinstance(seed, bool) or seed < 0
        ):
            raise ConfigurationError("Verification.Seed must be a nonnegative integer")
        vitis = self._data.get("Vitis", {})
        if not isinstance(vitis, Mapping):
            raise ConfigurationError("Vitis must be a mapping")
        run_vitis = vitis.get("Run", False)
        if not isinstance(run_vitis, bool):
            raise ConfigurationError("Vitis.Run must be a boolean")
        stage_defaults = dict(_VITIS_STAGE_DEFAULTS)
        stages = vitis.get("Stages", {})
        if not isinstance(stages, Mapping):
            raise ConfigurationError("Vitis.Stages must be a mapping")
        unknown_stages = sorted(stages.keys() - stage_defaults.keys())
        if unknown_stages:
            raise ConfigurationError(
                f"Unknown RAVEL configuration field: Vitis.Stages.{unknown_stages[0]}"
            )
        for stage, enabled in stages.items():
            if not isinstance(enabled, bool):
                raise ConfigurationError(f"Vitis.Stages.{stage} must be a boolean")
        stage_defaults.update(stages)
        self._data = {
            "Project": {
                "Name": project_name,
                "OutputDir": str(output_dir),
                "ForceReplace": force_replace,
            },
            "HLS": {
                "Backend": backend,
                "IOType": io_type,
                "Part": part,
                "ClockPeriod": clock_period,
                **_input_precision(hls),
                "Config": deepcopy(dict(hls["Config"])),
            },
            "Optimization": _resolve_optimization(self._data.get("Optimization")),
            "Verification": normalized_verification,
            "Vitis": {
                "Run": run_vitis,
                "Stages": stage_defaults,
            },
        }

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def to_dict(self) -> dict[str, Any]:
        """Return an independent dictionary representation."""

        return deepcopy(self._data)

    def to_yaml(self) -> str:
        """Serialize the configuration using stable field ordering."""

        import yaml

        return yaml.safe_dump(self.to_dict(), sort_keys=False)
