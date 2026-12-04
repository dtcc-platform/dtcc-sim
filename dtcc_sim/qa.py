"""Offline QA helpers for dtcc-sim simulation datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


SimulationQAStatus = Literal["present", "missing", "planned", "implemented"]

SIMULATION_DATASET_NAMES: tuple[str, ...] = (
    "urban_noise_simulation",
    "urban_flood_simulation",
    "urban_air_quality_simulation",
    "urban_heat_simulation",
    "urban_wind_simulation",
    "air_quality_field",
    "traffic_simulation",
)


@dataclass(frozen=True)
class SimulationDatasetQAFinding:
    """One static QA finding for a registered simulation dataset."""

    dataset: str
    field: str
    status: SimulationQAStatus
    message: str


@dataclass(frozen=True)
class SimulationValidationCase:
    """Documented validation case for one simulation family."""

    family: str
    dataset: str
    status: SimulationQAStatus
    scope: str
    test_reference: str
    notes: str


VALIDATION_CASES: tuple[SimulationValidationCase, ...] = (
    SimulationValidationCase(
        family="urban_dispersion", dataset="urban_air_quality_simulation", status="implemented",
        scope="real same-mesh P2 wind and closure coupling, direct bounded-solver equivalence, native fields and completed package provenance",
        test_reference="tests/test_dispersion_dataset.py",
        notes="Offline supplied meshes and generated-provider plumbing; no live city solve, measured pollution validation or city-scale cost claim.",
    ),
    SimulationValidationCase(
        family="shallow_water", dataset="urban_flood_simulation", status="implemented",
        scope="native mesh and package contracts, real-worker conservation, local-coordinate invariance, lake balance and repeated demos",
        test_reference="tests/test_shallow_water.py; tests/test_shallow_water_dataset.py; tests/test_shallow_water_demos.py",
        notes="Numerical tests use the common real DOLFINx 0.11 environment; live city demo is opt-in. These checks do not establish physical flood forecast accuracy.",
    ),
    SimulationValidationCase(
        family="helmholtz", dataset="urban_noise_simulation", status="implemented",
        scope="offline descriptor, validation, parameter plumbing, serialization, and convergence handling",
        test_reference="tests/test_helmholtz_dataset.py",
        notes="Dataset checks mock the workflow and do not run meshing or numerical solves; separate saved city comparisons cover the underlying solver.",
    ),
    SimulationValidationCase(
        family="urban_heat",
        dataset="urban_heat_simulation",
        status="implemented",
        scope=(
            "field attachment, boundary parameter plumbing, XDMF serialization, "
            "and tiny bounded Dirichlet box validation"
        ),
        test_reference="tests/test_urban_heat_dataset_v2.py",
        notes=(
            "Tiny FEniCSx validation checks finite values and bounds; full "
            "city-scale validation remains expensive/manual."
        ),
    ),
    SimulationValidationCase(
        family="urban_wind",
        dataset="urban_wind_simulation",
        status="implemented",
        scope=(
            "wind direction/profile math, VolumeMesh field contract checks, "
            "solver diagnostics, and stationary mixed-flow reference and failure tests"
        ),
        test_reference="tests/test_urban_wind.py; tests/test_benchmarks_aij.py",
        notes=(
            "Tiny FEniCSx cases check finite fields and diagnostics. The "
            "mixing-length default is compared with AIJ wind-tunnel cases A and "
            "B in benchmarks/aij: speed hit rates 0.76 (high-rise) and 0.53 "
            "(slab wake); city-scale CFD validation remains expensive/manual."
        ),
    ),
    SimulationValidationCase(
        family="air_quality_field",
        dataset="air_quality_field",
        status="implemented",
        scope=(
            "descriptor context, provider observation validation, unit "
            "propagation, scalar field attachment, tiny synthetic "
            "reconstruction, diagnostics, and XDMF serialization contract"
        ),
        test_reference=(
            "tests/test_air_quality_dataset_v2.py; "
            "tests/test_smooth_reconstruction.py"
        ),
        notes=(
            "Synthetic tests validate reconstruction plumbing and field "
            "contracts; live SMHI/provider drift remains outside default CI."
        ),
    ),
    SimulationValidationCase(
        family="traffic",
        dataset="traffic_simulation",
        status="implemented",
        scope=(
            "descriptor context, deterministic synthetic assignment, "
            "flow/capacity/travel-time attributes, one-way behavior, "
            "required DeSO statistics, diagnostics, and protobuf serialization"
        ),
        test_reference="tests/test_traffic.py",
        notes=(
            "Uses small synthetic roads/zones and no provider network access; "
            "real calibration and live upstream data remain out of default CI."
        ),
    ),
)


def simulation_validation_cases() -> tuple[SimulationValidationCase, ...]:
    """Return documented validation status for major simulation families."""
    return VALIDATION_CASES


def simulation_dataset_example_arguments(name):
    """Return minimal valid arguments for offline descriptor/context checks."""
    arguments = {"bounds": (0.0, 0.0, 1.0, 1.0)}
    if name == "urban_noise_simulation":
        arguments.update(h=5.0, output_dir="results/helmholtz-qa", mesh_cache_dir="meshes/helmholtz-qa")
    if name == "urban_flood_simulation":
        arguments.update(output_dir="results/shallow-water-qa")
    if name == "urban_air_quality_simulation":
        arguments.update(output_dir="results/dispersion-qa", source_center=(.5,.5,.5),
                         source_sigma=.2, source_strength=1.)
    return arguments


def simulation_dataset_descriptors():
    """Return registered dtcc-sim dataset descriptors by public dataset name."""
    import dtcc_core.datasets as datasets
    import dtcc_sim.datasets  # noqa: F401  Ensure registration side effects.

    descriptors = {}
    for name in SIMULATION_DATASET_NAMES:
        descriptor = getattr(datasets, name, None)
        if descriptor is None:
            raise RuntimeError(f"dtcc-sim dataset is not registered: {name}")
        descriptors[name] = descriptor
    return descriptors


def audit_simulation_dataset_contracts() -> tuple[SimulationDatasetQAFinding, ...]:
    """Audit registered simulation descriptors without running simulations."""
    findings: list[SimulationDatasetQAFinding] = []
    for name, descriptor in simulation_dataset_descriptors().items():
        description = descriptor.describe()
        _record_required_field(findings, name, description, "description")
        _record_required_field(findings, name, description, "result_kind")
        _record_required_field(findings, name, description, "python_return_type")
        _record_required_field(findings, name, description, "timeout_hint")
        if description.get("data_category") == "simulation":
            findings.append(
                SimulationDatasetQAFinding(
                    dataset=name,
                    field="data_category",
                    status="present",
                    message="data_category is simulation.",
                )
            )
        else:
            findings.append(
                SimulationDatasetQAFinding(
                    dataset=name,
                    field="data_category",
                    status="missing",
                    message="data_category must be simulation.",
                )
            )

        args = descriptor.validate(simulation_dataset_example_arguments(name))
        context = descriptor.create_context(args)
        if context.request.dataset_name == name and context.request.bounds:
            findings.append(
                SimulationDatasetQAFinding(
                    dataset=name,
                    field="context",
                    status="present",
                    message="descriptor can create Dataset v2 context offline.",
                )
            )
        else:
            findings.append(
                SimulationDatasetQAFinding(
                    dataset=name,
                    field="context",
                    status="missing",
                    message="descriptor context is missing dataset name or bounds.",
                )
            )
    return tuple(findings)


def _record_required_field(
    findings: list[SimulationDatasetQAFinding],
    dataset: str,
    description: dict,
    field: str,
) -> None:
    value = description.get(field)
    if value:
        findings.append(
            SimulationDatasetQAFinding(
                dataset=dataset,
                field=field,
                status="present",
                message=f"{field} is populated.",
            )
        )
    else:
        findings.append(
            SimulationDatasetQAFinding(
                dataset=dataset,
                field=field,
                status="missing",
                message=f"{field} is required for simulation dataset QA.",
            )
        )
