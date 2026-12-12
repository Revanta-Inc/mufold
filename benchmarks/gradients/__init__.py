"""Self-contained 3-tier GPU gradient verification suite for mufold folding & design ports."""

from benchmarks.gradients._adapters import (
    ALL_MODELS,
    AdapterConfig,
    DesignTask,
    ModelBundle,
    build_design_loss,
    build_design_task,
    load_model_bundle,
    resolve_model_names,
)
from benchmarks.gradients.checks import (
    check_descent_smoke,
    check_path_fd,
    evaluate_parity_pair,
    gradient_metrics,
    run_bundle_tier,
    run_tier1_fd,
    run_tier2_parity,
    run_tier3_descent,
)
from benchmarks.gradients.report import GradientReport, load_records, render_report

__all__ = [
    "ALL_MODELS",
    "AdapterConfig",
    "DesignTask",
    "GradientReport",
    "ModelBundle",
    "build_design_loss",
    "build_design_task",
    "check_descent_smoke",
    "check_path_fd",
    "evaluate_parity_pair",
    "gradient_metrics",
    "load_model_bundle",
    "load_records",
    "render_report",
    "resolve_model_names",
    "run_bundle_tier",
    "run_tier1_fd",
    "run_tier2_parity",
    "run_tier3_descent",
]
