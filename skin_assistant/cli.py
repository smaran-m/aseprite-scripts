from __future__ import annotations

import argparse
import json
import sys

from .analysis import (
    analyze_manifest, record_example, redo_last_record,
    refresh_state, reject_prediction, undo_last_record, write_ui_state,
)
from .safeio import SafetyError, initialize_source_guard


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="skin-assistant")
    subparsers = parser.add_subparsers(dest="command", required=True)
    guard = subparsers.add_parser("guard", help="snapshot a source before workspace creation")
    guard.add_argument("--source", required=True)
    guard.add_argument("--output-dir", required=True)
    analyze = subparsers.add_parser("analyze", help="analyze one exported semantic layer")
    analyze.add_argument("--manifest", required=True)
    analyze.add_argument("--output-dir", required=True)
    analyze.add_argument("--budget", type=int, default=8)
    record = subparsers.add_parser("record", help="record an artist-confirmed source-to-target example")
    record.add_argument("--state", required=True)
    record.add_argument("--unique-id", required=True)
    record.add_argument("--target", required=True)
    record.add_argument("--tier", choices=["A", "B", "C", "D"], required=True)
    record.add_argument("--generation-method", default="manual")
    record.add_argument("--target-x", type=int)
    record.add_argument("--target-y", type=int)
    record.add_argument("--trusted-example", action="append", default=[])
    record.add_argument("--prediction-distance", type=float)
    record.add_argument("--prediction-confidence")
    record.add_argument("--prediction-target")
    record.add_argument("--prediction-x", type=int)
    record.add_argument("--prediction-y", type=int)
    refresh = subparsers.add_parser("refresh", help="migrate derived state without losing recorded examples")
    refresh.add_argument("--state", required=True)
    ui_state = subparsers.add_parser("ui-state", help="write only the compact Aseprite UI projection")
    ui_state.add_argument("--state", required=True)
    undo = subparsers.add_parser("undo-last", help="remove one exact most-recent recorded result")
    undo.add_argument("--state", required=True)
    undo.add_argument("--unique-id", required=True)
    undo.add_argument("--recorded-at", required=True)
    redo = subparsers.add_parser("redo-last", help="reapply one exact most-recent undone result")
    redo.add_argument("--state", required=True)
    redo.add_argument("--unique-id", required=True)
    redo.add_argument("--recorded-at", required=True)
    reject = subparsers.add_parser("reject", help="reject a prediction and retain the cel as unresolved")
    reject.add_argument("--state", required=True)
    reject.add_argument("--unique-id", required=True)
    reject.add_argument("--trusted-example", action="append", required=True)
    reject.add_argument("--source-distance", type=float, required=True)
    reject.add_argument("--confidence-band", required=True)
    contour = subparsers.add_parser(
        "contour-evaluate", help="run the read-only contour retrieval/deformation prototype"
    )
    contour.add_argument("--state", required=True)
    contour.add_argument("--activity-start", type=int, default=0)
    contour.add_argument("--mode", choices=["retrieval", "warp", "both"], default="both")
    contour.add_argument("--regularization", type=float, default=10.0)
    contour.add_argument("--full", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "guard":
            before = initialize_source_guard(args.source, args.output_dir)
            print(json.dumps({"ok": True, "source": before.path, "sha256": before.sha256}))
            return 0
        if args.command == "analyze":
            state = analyze_manifest(args.manifest, args.output_dir, args.budget)
        elif args.command == "record":
            position = None
            if args.target_x is not None and args.target_y is not None:
                position = {"x": args.target_x, "y": args.target_y}
            prediction_position = None
            if args.prediction_x is not None and args.prediction_y is not None:
                prediction_position = {"x": args.prediction_x, "y": args.prediction_y}
            state = record_example(
                args.state,
                args.unique_id,
                args.target,
                args.tier,
                args.generation_method,
                position,
                args.trusted_example,
                args.prediction_distance,
                args.prediction_confidence,
                args.prediction_target,
                prediction_position,
            )
        elif args.command == "refresh":
            state = refresh_state(args.state)
        elif args.command == "ui-state":
            state = write_ui_state(args.state)
        elif args.command == "undo-last":
            state = undo_last_record(args.state, args.unique_id, args.recorded_at)
        elif args.command == "redo-last":
            state = redo_last_record(args.state, args.unique_id, args.recorded_at)
        elif args.command == "reject":
            state = reject_prediction(
                args.state, args.unique_id, args.trusted_example,
                args.source_distance, args.confidence_band,
            )
        else:
            from .contours import evaluate_contour_retrieval, evaluate_state_contours

            result = {}
            if args.mode in {"retrieval", "both"}:
                result["retrieval"] = evaluate_contour_retrieval(args.state, args.activity_start)
            if args.mode in {"warp", "both"}:
                result["warp"] = evaluate_state_contours(
                    args.state, args.activity_start, args.regularization
                )
            if not args.full:
                for section in result.values():
                    section.pop("rows", None)
                    for key in ("prediction_transfers", "manual_adjacent_transfers"):
                        if key in section:
                            section[key].pop("rows", None)
            print(json.dumps({"ok": True, **result}))
            return 0
        print(json.dumps({"ok": True, "recommend_next": state.get("recommend_next"), "coverage": state.get("coverage")}))
        return 0
    except (SafetyError, ValueError, OSError) as error:
        print(json.dumps({"ok": False, "error": str(error)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
