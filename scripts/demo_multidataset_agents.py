"""Summarize full saved evaluations or run artifact-backed dataset demos."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.multidataset_full_report import (
    DEFAULT_EVALUATION_ROOT,
    print_final_action_safety_summary,
    print_full_multidataset_report,
)


DATASETS = ("cmapss", "nasa_turbofan_ds2", "phm2024")
DEMO_ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError)
DEFAULT_TRACE_ROOT = ROOT / "reports" / "generated" / "multidataset_agent_demo"


def _trace_name(dataset: str, trace: dict[str, Any], role: str | None = None) -> str:
    if trace["roles_skipped"] and not trace["agent_results"]:
        safe_role = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(role or "unsupported"))
        return f"{dataset}_not_supported_{safe_role}.json"
    if dataset == "cmapss":
        unit = trace["metadata"]["unit_id"]
        cycle = trace["metadata"]["cycle"]
        return f"cmapss_{trace['metadata']['subset'].lower()}_unit{unit:03d}_cycle{cycle:03d}.json"
    if dataset == "nasa_turbofan_ds2":
        unit = trace["metadata"]["unit_id"]
        cycle = trace["metadata"]["cycle"]
        return f"nasa_turbofan_ds2_unit{unit:03d}_cycle{cycle:03d}.json"
    sample = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(trace["metadata"]["id"]))
    return f"phm2024_sample_{sample}.json"


def _save_trace(output_dir: Path, dataset: str, trace: dict[str, Any], role: str | None = None) -> Path:
    path = output_dir / "traces" / _trace_name(dataset, trace, role)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def _print_compact_demo_summary(
    runs: list[tuple[str, dict[str, Any], Path]],
    failures: list[dict[str, str]],
) -> None:
    """Print the useful example outputs without raw feature dumps."""

    print("\nDATASET EXAMPLES")
    if not runs:
        print("No dataset example completed.")
    for dataset, trace, _ in runs:
        metadata = trace["metadata"]
        predictions = {item["role"]: item for item in trace.get("predictions", [])}
        truth = trace.get("ground_truth", {})
        if dataset == "cmapss":
            label = (
                f"C-MAPSS {metadata.get('subset', '')} - engine "
                f"{metadata.get('unit_id', '?')} - cycle {metadata.get('cycle', '?')}"
            )
            prediction = predictions.get("PrognosticsAgent")
            if prediction:
                detail = f"RUL {prediction['predicted_rul_cycles']:.2f} cycles"
                if truth.get("status", "").startswith("available"):
                    detail += f" (example truth {truth['rul_cycles']:.2f})"
                detail += (
                    f"; tree spread {prediction['tree_spread_cycles']:.2f} cycles "
                    "(uncalibrated)"
                )
                twin = predictions.get("DigitalTwin")
                if twin:
                    detail += (
                        f"; RUL-derived HI {twin['predicted_health_index']:.3f} "
                        "(1=healthiest)"
                    )
            else:
                detail = "No RUL estimate produced."
            action = trace.get("action_advisory", {}).get("action")
            if action:
                detail += f"; advisory {action}"
        elif dataset == "nasa_turbofan_ds2":
            label = (
                f"NASA Simulation-2 - unit {metadata.get('unit_id', '?')} - "
                f"cycle {metadata.get('cycle', '?')}"
            )
            prediction = predictions.get("PrognosticsAgent")
            if prediction:
                detail = f"RUL {prediction['predicted_rul_cycles']:.2f} cycles"
                if truth.get("status", "").startswith("available"):
                    detail += f" (example truth {truth['rul_cycles']:.2f})"
                detail += (
                    f"; tree spread {prediction['tree_spread_cycles']:.2f} cycles "
                    "(uncalibrated)"
                )
            else:
                detail = "No RUL estimate produced."
        else:
            label = f"PHM 2024 - sample ID {metadata.get('id', '?')}"
            parts: list[str] = []
            classification = predictions.get("FaultyClassificationAgent")
            if classification:
                part = (
                    f"faulty={classification['faulty_prediction']} "
                    f"(p={classification['faulty_probability']:.4f}; "
                    f"threshold={classification['decision_threshold']:.4f})"
                )
                if "faulty" in truth:
                    part += f"; label={truth['faulty']}"
                parts.append(part)
            regression = predictions.get("TorqueMarginRegressionAgent")
            if regression:
                part = f"torque margin {regression['predicted_trq_margin']:.3f}"
                if "trq_margin" in truth:
                    part += f"; label={truth['trq_margin']:.3f}"
                parts.append(part)
            detail = "; ".join(parts) if parts else "No prediction produced."

        print(f"  {label}: {detail}")

    for failure in failures:
        print(f"  {failure['dataset']}: failed - {failure['reason']}")

    if runs and any(
        dataset in {"cmapss", "nasa_turbofan_ds2", "phm2024"}
        for dataset, _, _ in runs
    ):
        print("  Example labels are displayed only after the prediction is made.")

    if any(dataset == "cmapss" for dataset, _, _ in runs):
        print(
            "  Safety: any C-MAPSS action is advisory; the independent "
            "SafetyVerifier did not run."
        )
    if any(dataset == "phm2024" for dataset, _, _ in runs):
        print(
            "  PHM example labels are shown after prediction; this sample is not "
            "an independent holdout result."
        )
    if runs:
        print(f"  Detailed traces: {runs[0][2].parent}")


def _csv_data_rows(path: Path) -> int:
    with path.open("r", newline="", encoding="utf-8") as stream:
        return max(0, sum(1 for _ in csv.reader(stream)) - 1)


def _print_compact_evaluation_summary(evaluation_root: Path) -> None:
    """Validate saved predictions, then print only headline metrics."""

    root = Path(evaluation_root)
    # Preserve the full report's prediction-to-metric checks without printing
    # its long tables in the default compact view.
    with redirect_stdout(StringIO()):
        print_full_multidataset_report(root)

    cmapss = json.loads((root / "cmapss" / "results.json").read_text(encoding="utf-8"))
    nasa = json.loads((root / "nasa_ablation" / "results.json").read_text(encoding="utf-8"))
    phm = json.loads((root / "phm2024" / "results.json").read_text(encoding="utf-8"))

    cmapss_rows = []
    for subset in ("FD001", "FD002", "FD003", "FD004"):
        metrics = cmapss["subsets"][subset]["official_test_terminal_metrics"]
        cmapss_rows.append(f"{subset} {metrics['mae']:.2f}/{metrics['rmse']:.2f}")

    cycle_count = _csv_data_rows(
        root / "nasa_ablation" / "official_test_cycle_window_predictions.csv"
    )
    terminal_count = _csv_data_rows(
        root / "nasa_ablation" / "official_test_terminal_predictions.csv"
    )
    cycle = nasa["official_test_cycle_window_metrics"]
    terminal = nasa["official_test_terminal_unit_metrics"]

    phm_rows = int(phm["split"]["local_heldout_rows"])
    fault_f1 = phm["tasks"]["classification"]["metrics"]["local_heldout"]["positive_f1"]
    margin_mae = phm["tasks"]["regression"]["metrics"]["local_heldout"]["mae"]

    print("\nSAVED EVALUATION HIGHLIGHTS (separate datasets and tasks)")
    print("  Metrics were recomputed from saved predictions; no model retraining or split changes.")
    print(
        "  C-MAPSS official terminal test - MAE/RMSE cycles by subset: "
        + "; ".join(cmapss_rows)
    )
    print(
        f"  NASA Simulation-2 official test - cycle windows n={cycle_count}, "
        f"MAE {cycle['mae']:.2f}, RMSE {cycle['rmse']:.2f}; "
        f"terminal units n={terminal_count}, MAE {terminal['mae']:.2f}."
    )
    print(
        f"  PHM 2024 local row holdout - n={phm_rows:,} per task, "
        f"fault F1 {fault_f1:.4f}, torque-margin MAE {margin_mae:.4f}."
    )
    print(
        "  Limits: PHM is not asset-independent; NASA terminal scores use only "
        f"{terminal_count} test units."
    )
    print(f"  Full evaluation files: {root}")


def _run_all(args: argparse.Namespace, *, include_full_summary: bool = False) -> int:
    # Keep the full saved-report route independent from optional demo-only
    # dependencies (for example h5py used by the NASA sample adapter).
    from src.multidataset_agent_demo import (
        print_comparison_table,
        print_demo,
        print_input_preview,
        run_demo,
    )

    if args.role or args.unit_id is not None or args.sample_id is not None:
        raise ValueError(
            "For --dataset all, use --cmapss-unit-id, --nasa-unit-id, and "
            "--phm-sample-id; --role applies to one dataset at a time."
        )

    runs: list[tuple[str, dict[str, Any], Path]] = []
    failures: list[dict[str, str]] = []
    if args.verbose:
        print("Running all three dataset demos with their stable default examples.")
    else:
        print("Running the three saved dataset examples...")
    for index, dataset in enumerate(DATASETS, start=1):
        if args.verbose:
            print(f"Preparing {index}/3: {dataset} ...")
        try:
            if dataset == "cmapss":
                trace = run_demo(
                    dataset=dataset,
                    data_root=args.data_root,
                    subset=args.subset,
                    unit_id=args.cmapss_unit_id,
                    cycle=args.cmapss_cycle if args.cmapss_cycle is not None else args.cycle,
                )
            elif dataset == "nasa_turbofan_ds2":
                trace = run_demo(
                    dataset=dataset,
                    data_root=args.data_root,
                    unit_id=args.nasa_unit_id,
                    cycle=args.nasa_cycle if args.nasa_cycle is not None else args.cycle,
                )
            else:
                trace = run_demo(
                    dataset=dataset,
                    data_root=args.data_root,
                    sample_id=args.phm_sample_id,
                )
            trace_path = _save_trace(args.output_dir, dataset, trace)
            runs.append((dataset, trace, trace_path))
        except DEMO_ERRORS as error:
            reason = f"{type(error).__name__}: {error}"
            failures.append({"dataset": dataset, "reason": reason})
            print(f"  Could not run {dataset}: {reason}")

    summary_path = args.output_dir / "traces" / "all_datasets_comparison.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(
            {
                "runs": [trace for _, trace, _ in runs],
                "failures": failures,
                "comparison_note": "Task outputs use different units and are not pooled into one score.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    if args.verbose:
        print("\nSTEP 1 - Dataset examples and model input columns")
        for _, trace, _ in runs:
            print_input_preview(trace)

        print("\nSTEP 2 - Architecture stages used by each dataset route")
        _print_architecture_stages()

        print("\nSTEP 3 - Agent handoffs, predictions, and truth-after-prediction")
        for _, trace, trace_path in runs:
            print_demo(trace, trace_path)

        print_comparison_table([trace for _, trace, _ in runs], failures)
        print(f"\nCombined summary saved: {summary_path}")
    else:
        _print_compact_demo_summary(runs, failures)
    if include_full_summary:
        if args.verbose:
            print("\nFULL SAVED-EVALUATION RESULTS - all rows in each scored split")
            print_full_multidataset_report(args.evaluation_root)
        else:
            _print_compact_evaluation_summary(args.evaluation_root)
    cmapss_trace = next(
        (trace for dataset, trace, _ in runs if dataset == "cmapss"), None
    )
    cmapss_plan = None
    if cmapss_trace is not None:
        cmapss_plan_result = next(
            (
                result
                for result in cmapss_trace.get("agent_results", [])
                if result.get("task") == "rule_based_recovery_advisory"
            ),
            None,
        )
        if cmapss_plan_result is not None:
            cmapss_plan = cmapss_plan_result.get("prediction")
    if args.verbose:
        print_final_action_safety_summary(cmapss_plan)
    return 1 if failures else 0


def _print_architecture_stages() -> None:
    print("These stages describe the stable demo example for each dataset.")
    print("C-MAPSS (FD001 sample)")
    print("  1. Dataset router selects the C-MAPSS adapter and official engine ID.")
    print("  2. PrognosticsAgent uses the evaluated RUL model on observed cycles.")
    print("  3. DigitalTwin estimates state using the existing C-MAPSS prototype.")
    print("  4. RecoveryPlanningAgent produces a rule-based advisory for human review.")
    print("  Not run here: monitoring, diagnosis, independent SafetyVerifier.")
    print("NASA Turbofan Simulation-2")
    print("  1. Dataset router preserves NASA unit and flight-cycle IDs.")
    print("  2. Adapter aggregates completed 1 Hz samples into flight-cycle summaries.")
    print("  3. PrognosticsAgent predicts RUL from the selected rich-summary model.")
    print("  Not routed: C-MAPSS DigitalTwin and RecoveryPlanner.")
    print("PHM 2024")
    print("  1. Dataset router sends measurement rows to the PHM adapter; id stays metadata.")
    print("  2. FaultyClassificationAgent predicts condition; TorqueMarginRegressionAgent predicts margin.")
    print("  Not supported: RUL, sequence, DigitalTwin, and RecoveryPlanner roles.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        required=True,
        choices=("all", *DATASETS),
        help="run one example, or use all for the full saved benchmark report",
    )
    parser.add_argument(
        "--scope",
        choices=("combined", "full", "sample"),
        help="combined demo plus saved metrics (default for all), full results only, or sample walkthrough",
    )
    parser.add_argument(
        "--evaluation-root",
        type=Path,
        default=DEFAULT_EVALUATION_ROOT,
        help="saved full-evaluation reports and predictions used by --scope full",
    )
    parser.add_argument("--subset", choices=("FD001", "FD002", "FD003", "FD004"), default="FD001")
    parser.add_argument("--unit-id", type=int, help="stable unit selection for one C-MAPSS or NASA run")
    parser.add_argument("--cycle", type=int, default=30, help="stable observed cycle for RUL demos")
    parser.add_argument("--sample-id", help="stable PHM sample ID for one PHM run")
    parser.add_argument("--cmapss-unit-id", type=int, help="C-MAPSS selection when running all datasets")
    parser.add_argument("--cmapss-cycle", type=int, help="C-MAPSS cycle when running all datasets")
    parser.add_argument("--nasa-unit-id", type=int, help="NASA selection when running all datasets")
    parser.add_argument("--nasa-cycle", type=int, help="NASA cycle when running all datasets")
    parser.add_argument("--phm-sample-id", help="PHM selection when running all datasets")
    parser.add_argument(
        "--role",
        choices=(
            "prognostics", "digital_twin", "recovery_planner", "faulty_classifier",
            "torque_margin_regressor", "sequence_agent", "monitoring", "diagnosis", "safety_verifier",
        ),
        help="request one role; unsupported dataset/role pairs return not_supported",
    )
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_TRACE_ROOT)
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="show raw input previews, detailed agent handoffs, and full metric tables",
    )
    args = parser.parse_args()

    try:
        scope = args.scope or ("combined" if args.dataset == "all" else "sample")
        if scope == "full":
            if args.dataset != "all":
                raise ValueError("--scope full summarizes all datasets; use --dataset all.")
            if any(
                value is not None
                for value in (
                    args.unit_id,
                    args.sample_id,
                    args.cmapss_unit_id,
                    args.cmapss_cycle,
                    args.nasa_unit_id,
                    args.nasa_cycle,
                    args.phm_sample_id,
                    args.role,
                )
            ):
                raise ValueError("Example-selection and role flags are only valid with --scope sample.")
            if args.verbose:
                print_full_multidataset_report(args.evaluation_root)
                print_final_action_safety_summary()
            else:
                _print_compact_evaluation_summary(args.evaluation_root)
                print("  No recovery action or independent safety-verifier result is included in these benchmark scores.")
            return 0
        if scope == "combined":
            if args.dataset != "all":
                raise ValueError("--scope combined runs all dataset examples and summaries; use --dataset all.")
            return _run_all(args, include_full_summary=True)
        if args.dataset == "all":
            return _run_all(args)
        if (
            args.cmapss_unit_id is not None
            or args.cmapss_cycle is not None
            or args.nasa_unit_id is not None
            or args.nasa_cycle is not None
            or args.phm_sample_id is not None
        ):
            raise ValueError("Dataset-specific selection flags are only for --dataset all.")
        unit_id = args.unit_id
        sample_id = args.sample_id
        from src.multidataset_agent_demo import (
            print_demo,
            print_input_preview,
            run_demo,
        )

        trace = run_demo(
            dataset=args.dataset,
            data_root=args.data_root,
            subset=args.subset,
            unit_id=unit_id,
            cycle=args.cycle,
            sample_id=sample_id,
            requested_role=args.role,
        )
        trace_path = _save_trace(args.output_dir, args.dataset, trace, args.role)
        if args.verbose:
            print_input_preview(trace)
            print_demo(trace, trace_path)
        else:
            _print_compact_demo_summary(
                [(args.dataset, trace, trace_path)], []
            )
    except DEMO_ERRORS as error:
        print(f"Multi-dataset agent demo failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
