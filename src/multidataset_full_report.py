"""Summarize the complete saved multi-dataset evaluation predictions."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    r2_score,
)

from src.prognostics import compute_rul_metrics


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVALUATION_ROOT = ROOT / "reports" / "generated" / "evaluation_quality_20261115"
CMAPSS_SUBSETS = ("FD001", "FD002", "FD003", "FD004")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Full evaluation report is missing: {path}. "
            "This command reads saved evaluation outputs; it does not train models."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_metric_match(
    name: str, calculated: dict[str, float], saved: dict[str, float]
) -> None:
    for metric in ("mae", "rmse", "r2", "nasa_score"):
        if metric not in saved:
            continue
        if not np.isclose(
            calculated[metric], float(saved[metric]), rtol=1e-8, atol=1e-8
        ):
            raise ValueError(
                f"{name} {metric} does not match its saved evaluation report: "
                f"{calculated[metric]} != {saved[metric]}"
            )


def _print_table(
    headers: tuple[str, ...],
    rows: list[tuple[str, ...]],
    widths: tuple[int, ...] | None = None,
) -> None:
    all_rows = [headers, *rows]
    column_widths = [
        max(len(str(row[index])) for row in all_rows)
        for index in range(len(headers))
    ]
    if widths is not None:
        column_widths = [
            max(column_widths[index], widths[index])
            for index in range(len(headers))
        ]

    rule = "+" + "+".join("-" * (width + 2) for width in column_widths) + "+"

    def render(cells: tuple[str, ...] | list[str]) -> str:
        return "| " + " | ".join(
            str(cell).ljust(column_widths[index])
            for index, cell in enumerate(cells)
        ) + " |"

    print(rule)
    print(render(headers))
    print(rule)
    for row in rows:
        print(render(row))
    print(rule)


def _print_section(title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))


def _rul_metrics(frame: pd.DataFrame) -> dict[str, float]:
    if not {"rul", "predicted_rul"}.issubset(frame.columns):
        raise ValueError("RUL prediction file must contain rul and predicted_rul columns")
    return compute_rul_metrics(
        frame["rul"].to_numpy(dtype=float),
        frame["predicted_rul"].to_numpy(dtype=float),
    )


def _print_cmapss(root: Path) -> int:
    report = _read_json(root / "cmapss" / "results.json")
    if set(report.get("subsets", {})) != set(CMAPSS_SUBSETS):
        raise ValueError("Saved C-MAPSS report must contain FD001 through FD004")

    rows: list[tuple[str, ...]] = []
    total_test_units = 0
    for subset in CMAPSS_SUBSETS:
        result = report["subsets"][subset]
        split = result["splits"]
        prediction_path = root / "cmapss" / subset / "official_test_terminal_predictions.csv"
        if not prediction_path.is_file():
            raise FileNotFoundError(f"Full per-engine predictions are missing: {prediction_path}")
        predictions = pd.read_csv(prediction_path)
        unit_count = int(predictions["unit_id"].nunique())
        expected_count = int(split["official_test_units"])
        if len(predictions) != expected_count or unit_count != expected_count:
            raise ValueError(
                f"{subset} expected one terminal prediction for each of "
                f"{expected_count} official test units; found {len(predictions)} rows "
                f"across {unit_count} units"
            )
        metrics = _rul_metrics(predictions)
        _assert_metric_match(
            f"C-MAPSS {subset}", metrics, result["official_test_terminal_metrics"]
        )
        total_test_units += unit_count
        rows.append(
            (
                subset,
                f"{split['train_units']}/{split['validation_units']}/{expected_count}",
                str(unit_count),
                f"{metrics['mae']:.2f}",
                f"{metrics['rmse']:.2f}",
                f"{metrics['r2']:.3f}",
                f"{metrics['nasa_score']:.1f}",
            )
        )

    _print_section("STEP 3 | C-MAPSS: FD001-FD004")
    print("Task: remaining-useful-life regression | one terminal prediction per test engine")
    print("Fit / validation / test engine counts are shown in that order.")
    _print_table(
        ("Subset", "Fit / Val / Test", "Engines scored", "MAE", "RMSE", "R2", "NASA score"),
        rows,
    )
    print(f"Coverage: {total_test_units}/{total_test_units} official test engines across all four subsets.")
    print("Short test histories use their available readings only; no sensor rows are fabricated.")
    print(f"Per-engine result files: {root / 'cmapss'}\\<FD001-FD004>\\official_test_terminal_predictions.csv")
    return total_test_units


def _print_nasa(root: Path) -> tuple[int, int]:
    report = _read_json(root / "nasa_ablation" / "results.json")
    cycle_path = root / "nasa_ablation" / "official_test_cycle_window_predictions.csv"
    terminal_path = root / "nasa_ablation" / "official_test_terminal_predictions.csv"
    if not cycle_path.is_file() or not terminal_path.is_file():
        raise FileNotFoundError("Saved full NASA cycle-window or terminal predictions are missing")
    cycle_predictions = pd.read_csv(cycle_path)
    terminal_predictions = pd.read_csv(terminal_path)
    expected_units = {int(value) for value in report["official_test_unit_ids"]}
    if set(cycle_predictions["unit_id"].astype(int).unique()) != expected_units:
        raise ValueError("NASA cycle predictions do not cover exactly the official test units")
    if set(terminal_predictions["unit_id"].astype(int).unique()) != expected_units:
        raise ValueError("NASA terminal predictions do not cover exactly the official test units")

    aggregate = _rul_metrics(cycle_predictions)
    _assert_metric_match(
        "NASA cycle-window", aggregate, report["official_test_cycle_window_metrics"]
    )
    terminal_metrics = _rul_metrics(terminal_predictions)
    _assert_metric_match(
        "NASA terminal", terminal_metrics, report["official_test_terminal_unit_metrics"]
    )

    per_unit_rows: list[tuple[str, ...]] = []
    for unit_id, unit_predictions in cycle_predictions.groupby("unit_id", sort=True):
        metrics = _rul_metrics(unit_predictions)
        per_unit_rows.append(
            (
                str(int(unit_id)),
                str(len(unit_predictions)),
                f"{metrics['mae']:.2f}",
                f"{metrics['rmse']:.2f}",
                f"{metrics['nasa_score']:.2f}",
            )
        )

    _print_section("STEP 4 | NASA TURBOFAN SIMULATION-2")
    print("Task: remaining-useful-life regression | official test split")
    print(
        f"Official test units: {', '.join(str(value) for value in sorted(expected_units))}; "
        f"feature representation: {report['feature_selection']['selected_representation']}."
    )
    print("Every completed test flight cycle is scored, followed by one terminal prediction per unit.")
    _print_table(
        ("Official unit", "Cycles scored", "Cycle MAE", "Cycle RMSE", "NASA score"),
        per_unit_rows,
    )
    terminal_rows = [
        (
            str(int(row.unit_id)),
            str(int(row.end_cycle)),
            f"{float(row.rul):.2f}",
            f"{float(row.predicted_rul):.2f}",
            f"{abs(float(row.predicted_rul) - float(row.rul)):.2f}",
        )
        for row in terminal_predictions.sort_values("unit_id").itertuples(index=False)
    ]
    print("Terminal-cycle prediction by unit:")
    _print_table(
        ("Unit", "Last cycle", "Actual RUL", "Predicted RUL", "Abs. error"),
        terminal_rows,
    )
    print(
        f"Cycle-window total ({len(cycle_predictions)} predictions): "
        f"MAE={aggregate['mae']:.2f}, RMSE={aggregate['rmse']:.2f}, "
        f"R2={aggregate['r2']:.3f}, NASA={aggregate['nasa_score']:.2f}"
    )
    print(
        f"Terminal total ({len(terminal_predictions)} units): "
        f"MAE={terminal_metrics['mae']:.2f}, RMSE={terminal_metrics['rmse']:.2f}, "
        f"NASA={terminal_metrics['nasa_score']:.2f}. With three test units, "
        "treat this estimate as uncertain."
    )
    return len(cycle_predictions), len(terminal_predictions)


def _classification_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    actual = frame["faulty_actual"].to_numpy(dtype=int)
    predicted = frame["faulty_predicted"].to_numpy(dtype=int)
    probability = frame["faulty_probability"].to_numpy(dtype=float)
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    return {
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "pr_auc": float(average_precision_score(actual, probability)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "confusion_matrix": matrix.tolist(),
    }


def _regression_metrics(frame: pd.DataFrame) -> dict[str, float]:
    actual = frame["trq_margin_actual"].to_numpy(dtype=float)
    predicted = frame["trq_margin_predicted"].to_numpy(dtype=float)
    error = predicted - actual
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "r2": float(r2_score(actual, predicted)),
    }


def _print_phm(root: Path) -> int:
    report = _read_json(root / "phm2024" / "results.json")
    classification_path = root / "phm2024" / "classification_local_heldout_predictions.csv.gz"
    regression_path = root / "phm2024" / "regression_local_heldout_predictions.csv.gz"
    if not classification_path.is_file() or not regression_path.is_file():
        raise FileNotFoundError("Saved full PHM held-out predictions are missing")
    classification = pd.read_csv(classification_path)
    regression = pd.read_csv(regression_path)
    split = report["split"]
    expected_rows = int(split["local_heldout_rows"])
    if len(classification) != expected_rows or len(regression) != expected_rows:
        raise ValueError(
            f"PHM held-out prediction files should each contain {expected_rows} rows"
        )

    cls_metrics = _classification_metrics(classification)
    reg_metrics = _regression_metrics(regression)
    saved_cls = report["tasks"]["classification"]["metrics"]["local_heldout"]
    saved_reg = report["tasks"]["regression"]["metrics"]["local_heldout"]
    for key in ("positive_precision", "positive_recall", "positive_f1", "pr_auc_average_precision", "balanced_accuracy"):
        calculated_key = {
            "positive_precision": "precision",
            "positive_recall": "recall",
            "positive_f1": "f1",
            "pr_auc_average_precision": "pr_auc",
        }.get(key, key)
        if not np.isclose(cls_metrics[calculated_key], float(saved_cls[key]), rtol=1e-8, atol=1e-8):
            raise ValueError(f"PHM classifier {key} differs from the saved evaluation report")
    for key in ("mae", "rmse", "r2"):
        if not np.isclose(reg_metrics[key], float(saved_reg[key]), rtol=1e-8, atol=1e-8):
            raise ValueError(f"PHM regressor {key} differs from the saved evaluation report")

    tn, fp, fn, tp = cls_metrics["confusion_matrix"][0][0], cls_metrics["confusion_matrix"][0][1], cls_metrics["confusion_matrix"][1][0], cls_metrics["confusion_matrix"][1][1]
    cls_baseline = report["baselines"]["classification"]["metrics"]["local_heldout"]
    reg_baseline = report["baselines"]["regression"]["metrics"]["local_heldout"]

    _print_section("STEP 5 | PHM 2024")
    print("Tasks: faulty-condition classification and torque-margin regression")
    print(
        f"Local labeled split rows: fit={split['fit_rows']:,}, "
        f"validation={split['validation_rows']:,}, held-out={expected_rows:,}."
    )
    print("Exact duplicate feature groups were kept together across splits.")
    print("This is a row holdout from labeled training data; PHM supplies no asset IDs.")
    _print_table(
        ("Fault classification", "Precision", "Recall", "F1", "PR-AUC", "Balanced accuracy"),
        [
            (
                "Faulty classifier",
                f"{cls_metrics['precision']:.4f}",
                f"{cls_metrics['recall']:.4f}",
                f"{cls_metrics['f1']:.4f}",
                f"{cls_metrics['pr_auc']:.4f}",
                f"{cls_metrics['balanced_accuracy']:.4f}",
            ),
            (
                "Prior baseline",
                f"{cls_baseline['positive_precision']:.4f}",
                f"{cls_baseline['positive_recall']:.4f}",
                f"{cls_baseline['positive_f1']:.4f}",
                f"{cls_baseline['pr_auc_average_precision']:.4f}",
                f"{cls_baseline['balanced_accuracy']:.4f}",
            ),
        ],
    )
    print("Confusion matrix (actual rows 0/1; predicted columns 0/1):")
    _print_table(
        ("Actual \\ Predicted", "Healthy (0)", "Faulty (1)"),
        [("Healthy (0)", str(tn), str(fp)), ("Faulty (1)", str(fn), str(tp))],
    )
    _print_table(
        ("Torque-margin regression", "Rows", "MAE", "RMSE", "R2"),
        [
            ("Torque-margin regressor", f"{expected_rows:,}", f"{reg_metrics['mae']:.4f}", f"{reg_metrics['rmse']:.4f}", f"{reg_metrics['r2']:.4f}"),
            ("Training-mean baseline", f"{expected_rows:,}", f"{reg_baseline['mae']:.4f}", f"{reg_baseline['rmse']:.4f}", f"{reg_baseline['r2']:.4f}"),
        ],
    )
    print("Official PHM validation/test files were not scored because labels are unavailable.")
    return expected_rows


def print_full_multidataset_report(evaluation_root: Path = DEFAULT_EVALUATION_ROOT) -> None:
    """Verify and print full-data results from saved evaluation prediction files."""

    root = Path(evaluation_root)
    print("+" + "=" * 76 + "+")
    print(f"| {'COMPLETE MULTI-DATASET EVALUATION':<74} |")
    print(f"| {'Full saved predictions | no retraining | no split changes':<74} |")
    print("+" + "=" * 76 + "+")
    print(f"Evaluation files: {root}")
    print(
        "This report covers saved test/holdout predictions. It does not score "
        "training rows or choose models using test results."
    )

    _print_section("STEP 1 | DATASET COVERAGE")
    _print_table(
        ("Dataset", "Evaluation coverage", "Task"),
        [
            ("C-MAPSS", "4 subsets; 707 terminal engines", "RUL regression"),
            ("NASA Simulation-2", "115 cycles; 3 official test units", "RUL regression"),
            ("PHM 2024", "148,486 local holdout rows per task", "classification + regression"),
        ],
    )

    _print_section("STEP 2 | EVALUATION ARCHITECTURE STAGES")
    architecture = (
        (
            "C-MAPSS",
            "coordinator -> C-MAPSS adapter -> train-fitted preprocessing -> evaluated RF RUL model -> terminal-engine scoring",
        ),
        (
            "NASA Simulation-2",
            "coordinator -> NASA adapter -> completed 1 Hz flight cycles -> rich summaries -> selected RF RUL model -> cycle and terminal scoring",
        ),
        (
            "PHM 2024",
            "coordinator -> PHM row adapter -> fit-only preprocessing -> faulty classifier + torque regressor -> local holdout scoring",
        ),
    )
    for dataset, stages in architecture:
        print(f"{dataset}:")
        print(textwrap.fill(stages, width=100, initial_indent="  ", subsequent_indent="    "))
    print("Twin/planner run only in the C-MAPSS sample prototype; they do not produce these benchmark scores.")

    cmapss_test_engines = _print_cmapss(root)
    nasa_cycle_rows, nasa_terminal_units = _print_nasa(root)
    phm_heldout_rows = _print_phm(root)

    _print_section("STEP 6 | RUN TOTALS AND INTERPRETATION")
    _print_table(
        ("Dataset", "Scored predictions", "How to read the result"),
        [
            ("C-MAPSS", f"{cmapss_test_engines} terminal engine RULs", "Compare within each FD subset"),
            ("NASA Simulation-2", f"{nasa_cycle_rows} cycles + {nasa_terminal_units} terminals", "Only 3 official test units"),
            ("PHM 2024", f"{phm_heldout_rows:,} rows per task", "No asset IDs; not engine-level"),
        ],
    )
    print("RUL, fault classification, and torque margin use different targets and units; their scores are not pooled.")
    print("C-MAPSS Twin/planner checks are prototype assumptions, not evidence of action effectiveness or physical safety.")


def print_final_action_safety_summary(
    cmapss_plan: dict[str, Any] | None = None,
) -> None:
    """Print action outcomes without implying an unrun safety check was passed."""

    print("\nFINAL ACTION / SAFETY STATUS")
    print("=" * 76)
    if cmapss_plan:
        action = cmapss_plan.get("selected_action", "none")
        decision = cmapss_plan.get("decision_status", "unknown")
        print("C-MAPSS:")
        print(f"  Recovery planner: {action} ({decision}; advisory only, not executed).")
        print("  Independent SafetyVerifier: NOT RUN in this artifact-backed route.")
        print("  Planner eligibility checks are not safety approval; human review is required.")
        print("  The Digital Twin's action effects are prototype assumptions.")
    else:
        print("C-MAPSS:")
        print("  No action was produced by the full saved RUL evaluation.")
        print("  The independent SafetyVerifier and Twin/planner action route were not run.")

    print("NASA Turbofan Simulation-2:")
    print("  Action: not_supported. The route produces RUL estimates only; no validated action or safety policy ran.")
    print("PHM 2024:")
    print("  Action: not_supported. The route produces fault and torque-margin predictions; no action or safety policy ran.")
    print("No physical action was executed for any dataset in this command.")
