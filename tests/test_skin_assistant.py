from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

from skin_assistant.analysis import (
    analyze_manifest, deduplicate_entries, record_example,
    redo_last_record, refresh_state, reject_prediction, undo_last_record, write_ui_state,
)
from skin_assistant.coordinates import crop_to_global, global_to_crop, propagate_position
from skin_assistant.contours import (
    best_translation_difference, fit_contour_deformation, fit_contour_interpolation,
    opaque_global_pixels, pixel_difference, warp_pixels,
)
from skin_assistant.descriptors import image_distance, image_distance_fast
from skin_assistant.experiments.spline_predictions import render_spline_candidate
from skin_assistant.png import RGBAImage, encode_png, read_png
from skin_assistant.safeio import OutputRoot, SafetyError, initialize_source_guard, snapshot


def image(rows: list[str], color=(220, 80, 60, 255)) -> RGBAImage:
    height, width = len(rows), len(rows[0])
    pixels = bytearray()
    for row in rows:
        for symbol in row:
            pixels.extend(color if symbol == "#" else (0, 0, 0, 0))
    return RGBAImage(width, height, bytes(pixels))


class Fixture:
    def __init__(self, directory: Path, sprites: list[RGBAImage]) -> None:
        self.source = directory / "source" / "knight.aseprite"
        self.source.parent.mkdir()
        self.source.write_bytes(b"synthetic immutable source")
        self.workspace_dir = directory / "skin_work"
        self.workspace_dir.mkdir()
        self.workspace = self.workspace_dir / "knight_skin_WORKING.aseprite"
        self.workspace.write_bytes(b"synthetic writable workspace")
        self.root = self.workspace_dir / ".skin-assistant" / "test-workspace"
        (self.root / "input").mkdir(parents=True)
        (self.root / "examples").mkdir()
        unique = []
        for index, sprite in enumerate(sprites, 1):
            item_id = f"u{index:04d}"
            path = self.root / "input" / f"{item_id}.png"
            path.write_bytes(encode_png(sprite))
            unique.append(
                {
                    "id": item_id,
                    "source_png": str(path),
                    "bbox": {"x": 50 + index, "y": 60, "width": sprite.width, "height": sprite.height},
                    "occurrences": [
                        {
                            "frame": index,
                            "position": {"x": 50 + index, "y": 60},
                            "tag": "Run",
                            "context": {"possible_occluding_layers": []},
                        }
                    ],
                }
            )
        self.manifest = self.root / "input" / "manifest.json"
        self.manifest.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "workspace_id": "test-workspace",
                    "source_asset": {"path": str(self.source)},
                    "workspace_file": str(self.workspace),
                    "semantic_layer": {"name": "Shoe", "path": "3"},
                    "canvas": {"width": 128, "height": 128},
                    "unique_cels": unique,
                }
            ),
            encoding="utf-8",
        )
        initialize_source_guard(self.source, self.root)


class PngAndCoordinatesTests(unittest.TestCase):
    def test_rgba_png_round_trip_preserves_transparency_exactly(self) -> None:
        original = image([".#.", "###", "..."])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sprite.png"
            path.write_bytes(encode_png(original))
            self.assertEqual(read_png(path), original)

    def test_crop_global_coordinate_round_trip_and_position_delta(self) -> None:
        bbox = {"x": 47, "y": 61, "width": 10, "height": 8}
        local = global_to_crop(52, 66, bbox)
        self.assertEqual(local, (5, 5))
        self.assertEqual(crop_to_global(*local, bbox), (52, 66))
        self.assertEqual(
            propagate_position({"x": 47, "y": 61}, {"x": 47, "y": 61}, {"x": 49, "y": 58}),
            {"x": 49, "y": 58},
        )


class ContourPrototypeTests(unittest.TestCase):
    def test_source_contour_translation_transfers_target_without_residual(self) -> None:
        left = image(["###..", "###..", "....."])
        right = image(["..###", "..###", "....."])
        deformation = fit_contour_deformation(left, right)
        predicted = warp_pixels(left, (0, 0), deformation)
        final = opaque_global_pixels(right, (0, 0))
        self.assertEqual(pixel_difference(predicted, final)["total_changed"], 0)

    def test_finished_target_contours_can_interpolate_a_midpoint(self) -> None:
        left = image(["##..", "##.."])
        right = image(["..##", "..##"])
        deformation = fit_contour_interpolation(left, right, 0.5)
        predicted = warp_pixels(left, (0, 0), deformation)
        expected = opaque_global_pixels(image([".##.", ".##."]), (0, 0))
        self.assertEqual(pixel_difference(predicted, expected)["total_changed"], 0)
        self.assertEqual(deformation.diagnostics["interpolation_amount"], 0.5)

    def test_position_independent_difference_removes_whole_cel_motion(self) -> None:
        sprite = image([".#.", "###"])
        predicted = opaque_global_pixels(sprite, (2, 3))
        final = opaque_global_pixels(sprite, (9, -4))
        difference = best_translation_difference(predicted, final)
        self.assertEqual(difference["total_changed"], 0)
        self.assertEqual(difference["translation"], {"x": 7, "y": -7})

    def test_numpy_distance_path_is_exactly_compatible(self) -> None:
        left = image(["###.", ".##.", "..#."])
        right = image([".###", ".##.", ".#.."])
        self.assertEqual(image_distance_fast(left, right), image_distance(left, right))


class SafetyAndAnalysisTests(unittest.TestCase):
    def test_analysis_keeps_source_hash_and_mtime_and_writes_only_output_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), [image(["##", "##"]), image([".#", "##"]), image(["##.", ".##"])])
            before = snapshot(fixture.source)
            state = analyze_manifest(fixture.manifest, fixture.root, budget=2)
            after = snapshot(fixture.source)
            self.assertEqual(before, after)
            self.assertTrue((fixture.root / "metadata" / "state.json").is_file())
            persisted = json.loads((fixture.root / "metadata" / "state.json").read_text())
            ui_state = json.loads((fixture.root / "metadata" / "ui_state.json").read_text())
            self.assertNotIn("pair_diagnostics", persisted)
            self.assertEqual(ui_state["ui_state_schema_version"], 2)
            self.assertEqual(ui_state["workspace_id"], "test-workspace")
            self.assertEqual(ui_state["semantic_layer"], state["semantic_layer"])
            self.assertNotIn("items", ui_state)
            self.assertNotIn("distance_matrix", ui_state)
            self.assertNotIn("base_training_rows", ui_state)
            self.assertNotIn("base_recommendations", ui_state)
            self.assertEqual(ui_state["recommend_next"], state["recommend_next"])
            self.assertTrue((fixture.root / "metadata" / "pair_diagnostics.json").is_file())
            self.assertNotIn("\n  ", (fixture.root / "metadata" / "state.json").read_text())
            self.assertTrue(all(
                "context" not in occurrence
                for item in persisted["items"] for occurrence in item["occurrences"]
            ))
            self.assertEqual(set(state["selection_methods"]), {
                "chronological_uniform", "random_seed_0", "clustering_medoids",
                "farthest_point_kcenter", "expected_coverage"
            })
            self.assertEqual(state["coverage"]["trusted_unique_cels"], 0)

    def test_output_root_rejects_escape_and_protected_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source.aseprite"
            source.write_bytes(b"art")
            root = OutputRoot(base / "output", [source])
            with self.assertRaises(SafetyError):
                root.resolve("../escape.json")
            with self.assertRaises(SafetyError):
                OutputRoot(source, [source])

    def test_exact_duplicate_grouping_preserves_all_occurrence_positions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root_path = Path(directory) / "out"
            root = OutputRoot(root_path)
            first = root_path / "a.png"
            second = root_path / "b.png"
            payload = encode_png(image(["##", ".#"]))
            first.write_bytes(payload)
            second.write_bytes(payload)
            entries = [
                {"frame": 9, "position": {"x": 12, "y": 4}, "bbox": {"x": 12, "y": 4, "width": 2, "height": 2}, "source_png": str(first)},
                {"frame": 2, "position": {"x": 7, "y": 8}, "bbox": {"x": 7, "y": 8, "width": 2, "height": 2}, "source_png": str(second)},
            ]
            groups = deduplicate_entries(entries, root)
            self.assertEqual(len(groups), 1)
            self.assertEqual([occ["frame"] for occ in groups[0]["occurrences"]], [2, 9])
            self.assertEqual(groups[0]["occurrences"][1]["position"], {"x": 12, "y": 4})

    def test_tier_d_is_not_trusted_but_tier_a_enables_retrieval(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), [image(["##", "##"]), image([".#", "##"]), image(["#..", "###"])])
            analyze_manifest(fixture.manifest, fixture.root, budget=2)
            target_d = fixture.root / "examples" / "d.png"
            target_d.write_bytes(encode_png(image(["##", "##"])))
            state = record_example(fixture.root / "metadata" / "state.json", "u0001", target_d, "D", "raw-suggestion")
            self.assertEqual(state["coverage"]["trusted_unique_cels"], 0)
            self.assertEqual(state["retrieval"]["u0002"], [])
            target_a = fixture.root / "examples" / "a.png"
            target_a.write_bytes(encode_png(image(["##", ".#"])))
            state = record_example(fixture.root / "metadata" / "state.json", "u0001", target_a, "A", "manual")
            self.assertEqual(state["coverage"]["trusted_unique_cels"], 1)
            self.assertEqual(state["retrieval"]["u0002"][0]["example_id"], "u0001")
            self.assertEqual(state["examples"]["u0001"]["tier"], "A")
            self.assertEqual(sum(value["unique_id"] == "u0001" for value in state["activity_log"]), 1)

    def test_duplicate_trusted_record_requires_targeted_undo(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), [image(["##", "##"])])
            analyze_manifest(fixture.manifest, fixture.root, budget=1)
            target = fixture.root / "examples" / "manual.png"
            target.write_bytes(encode_png(image(["##", "##"])))
            record_example(fixture.root / "metadata" / "state.json", "u0001", target, "A", "manual")
            with self.assertRaisesRegex(ValueError, "undo it before recording again"):
                record_example(fixture.root / "metadata" / "state.json", "u0001", target, "A", "manual")

    def test_tier_c_is_retained_with_reduced_retrieval_weight(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), [image(["##", "##"]), image([".#", "##"])])
            analyze_manifest(fixture.manifest, fixture.root, budget=1)
            target = fixture.root / "examples" / "accepted.png"
            target.write_bytes(encode_png(image(["##", "##"])))
            state = record_example(fixture.root / "metadata" / "state.json", "u0001", target, "C", "explicit-accept")
            match = state["retrieval"]["u0002"][0]
            self.assertEqual(state["examples"]["u0001"]["trusted_weight"], 0.5)
            self.assertGreaterEqual(match["trust_adjusted_distance"], match["distance"])

    def test_completion_is_separate_from_reference_coverage_and_prediction_keeps_position(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), [
                image(["##", "##"], color=(220, 80, 60, 255)),
                image(["##", "##"], color=(30, 170, 220, 255)),
            ])
            state = analyze_manifest(fixture.manifest, fixture.root, budget=1)
            first_id = state["recommend_next"]["id"]
            target = fixture.root / "examples" / "manual.png"
            target.write_bytes(encode_png(image([".#", "##"], color=(80, 220, 100, 255))))
            state = record_example(fixture.root / "metadata" / "state.json", first_id, target, "A", "manual")
            self.assertEqual(state["completion"]["completed_unique_cels"], 1)
            self.assertEqual(state["retrieval_coverage"]["covered_unique_cels"], 2)
            self.assertEqual(state["recommend_next"]["mode"], "prediction")
            prediction = state["recommend_next"]["prediction"]
            self.assertNotIn("contour-spline", prediction["method"])
            self.assertTrue(all(
                "contour-spline" not in value["method"]
                for value in prediction["alternatives"]
            ))
            copy_base = prediction
            self.assertEqual(
                copy_base["position_policy"],
                "center-target-on-current-source-bbox",
            )
            self.assertEqual(state["prediction_distance_threshold"], 0.050)
            self.assertEqual(state["prediction_high_confidence_threshold"], 0.010)
            self.assertEqual(state["prediction_review_threshold"], 0.018)
            self.assertNotIn("example_target_position", prediction)
            predicted_id = state["recommend_next"]["id"]
            predicted_target = fixture.root / "examples" / "predicted.png"
            predicted_target.write_bytes(target.read_bytes())
            state = record_example(
                fixture.root / "metadata" / "state.json", predicted_id, predicted_target,
                "C", "prediction-accepted", trusted_examples_used=[first_id],
            )
            correction = state["examples"][predicted_id]["correction_diagnostics"]
            self.assertIn("position_independent_rgba_change", correction["source_to_final"])
            self.assertIn("position_independent_shape_change", correction["source_to_final"])
            self.assertIn("prediction_to_final_shape_change", correction)
            self.assertTrue(correction["exact_target_bitmap"])
            self.assertEqual(correction["target_analogy_distance"], 0.0)
            self.assertEqual(correction["global_pixel_correction"]["total_changed"], 0)
            self.assertEqual(
                correction["position_independent_pixel_correction"]["total_changed"], 0
            )

    def test_recording_writes_timestamped_frame_reports_and_refresh_preserves_examples(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), [image(["##", ".#"]), image([".#", "##"])])
            state = analyze_manifest(fixture.manifest, fixture.root, budget=1)
            item_id = state["recommend_next"]["id"]
            target = fixture.root / "examples" / "tracked.png"
            target.write_bytes(encode_png(image(["##", "##"])))
            state = record_example(fixture.root / "metadata" / "state.json", item_id, target, "A", "manual")
            self.assertTrue(state["activity_log"][0]["recorded_at"].endswith("+00:00"))
            self.assertEqual(state["activity_log"][0]["representative_frame"], int(item_id[1:]))
            ui_state = json.loads((fixture.root / "metadata" / "ui_state.json").read_text())
            self.assertEqual(set(ui_state["activity_log"][0]), {"unique_id", "recorded_at"})
            self.assertEqual(
                set(ui_state["examples"][item_id]),
                {"tier", "target_png", "target_position", "generation_method"},
            )
            self.assertTrue((fixture.root / "metadata" / "manual_work_report.json").is_file())
            self.assertTrue((fixture.root / "metadata" / "manual_work_report.csv").is_file())
            state.pop("completion")
            state["pair_diagnostics"] = {"legacy-pair": {"distance": 0.25}}
            state["items"][0]["occurrences"][0]["context"] = {"legacy": True}
            (fixture.root / "metadata" / "state.json").write_text(json.dumps(state), encoding="utf-8")
            migrated = refresh_state(fixture.root / "metadata" / "state.json")
            self.assertIn(item_id, migrated["examples"])
            self.assertEqual(migrated["completion"]["completed_unique_cels"], 1)
            persisted = json.loads((fixture.root / "metadata" / "state.json").read_text())
            self.assertNotIn("pair_diagnostics", persisted)
            self.assertNotIn("context", persisted["items"][0]["occurrences"][0])
            self.assertEqual(
                json.loads((fixture.root / "metadata" / "pair_diagnostics.json").read_text()),
                {"legacy-pair": {"distance": 0.25}},
            )

    def test_ui_projection_can_be_recreated_without_rewriting_authoritative_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), [image(["##", ".#"]), image([".#", "##"])])
            analyze_manifest(fixture.manifest, fixture.root, budget=1)
            state_path = fixture.root / "metadata" / "state.json"
            ui_path = fixture.root / "metadata" / "ui_state.json"
            state_bytes = state_path.read_bytes()
            ui_path.unlink()
            write_ui_state(state_path)
            self.assertEqual(state_path.read_bytes(), state_bytes)
            self.assertEqual(json.loads(ui_path.read_text())["ui_state_schema_version"], 2)

    def test_nested_layer_session_is_allowed_inside_skin_assistant_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), [image(["##", "##"])])
            nested = fixture.root / "layers" / "robe-4"
            (nested / "input").mkdir(parents=True)
            (nested / "examples").mkdir()
            nested_manifest = nested / "input" / "manifest.json"
            value = json.loads(fixture.manifest.read_text(encoding="utf-8"))
            source_png = nested / "input" / "u0001.png"
            source_png.write_bytes((fixture.root / "input" / "u0001.png").read_bytes())
            value["unique_cels"][0]["source_png"] = str(source_png)
            value["workspace_id"] = "test-workspace::4"
            nested_manifest.write_text(json.dumps(value), encoding="utf-8")
            initialize_source_guard(fixture.source, nested)
            state = analyze_manifest(nested_manifest, nested, budget=1)
            self.assertEqual(state["workspace_id"], "test-workspace::4")

    def test_targeted_undo_only_removes_exact_most_recent_record(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), [image(["##", "##"]), image([".#", "##"])])
            analyze_manifest(fixture.manifest, fixture.root, budget=1)
            first_target = fixture.root / "examples" / "first.png"
            second_target = fixture.root / "examples" / "second.png"
            first_target.write_bytes(encode_png(image(["##", ".#"])))
            second_target.write_bytes(encode_png(image(["#.", "##"])))
            state = record_example(fixture.root / "metadata" / "state.json", "u0001", first_target, "A", "manual")
            state = record_example(fixture.root / "metadata" / "state.json", "u0002", second_target, "A", "manual")
            last = state["activity_log"][-1]
            with self.assertRaises(ValueError):
                undo_last_record(fixture.root / "metadata" / "state.json", "u0001", last["recorded_at"])
            state = undo_last_record(
                fixture.root / "metadata" / "state.json", last["unique_id"], last["recorded_at"]
            )
            self.assertIn("u0001", state["examples"])
            self.assertNotIn("u0002", state["examples"])
            self.assertEqual(state["completion"]["completed_unique_cels"], 1)
            report = json.loads((fixture.root / "metadata" / "manual_work_report.json").read_text())
            self.assertEqual([row["unique_id"] for row in report["examples"]], ["u0001"])

    def test_undo_redo_use_exact_durable_history(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), [image(["##", "##"]), image([".#", "##"])])
            analyze_manifest(fixture.manifest, fixture.root, budget=1)
            target = fixture.root / "examples" / "first.png"
            target.write_bytes(encode_png(image(["##", ".#"])))
            state = record_example(
                fixture.root / "metadata" / "state.json", "u0001", target, "A", "manual"
            )
            recorded_at = state["activity_log"][-1]["recorded_at"]
            self.assertEqual(state["document_revision"], 1)
            state = undo_last_record(
                fixture.root / "metadata" / "state.json", "u0001", recorded_at
            )
            self.assertNotIn("u0001", state["examples"])
            self.assertEqual(state["redo_stack"][-1]["recorded_at"], recorded_at)
            self.assertEqual(state["document_revision"], 2)
            ui_state = json.loads(
                (fixture.root / "metadata" / "ui_state.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                ui_state["redo_stack"][-1]["example"]["trusted_examples_used"], []
            )
            state = redo_last_record(
                fixture.root / "metadata" / "state.json", "u0001", recorded_at
            )
            self.assertIn("u0001", state["examples"])
            self.assertEqual(state["activity_log"][-1]["recorded_at"], recorded_at)
            self.assertEqual(state["redo_stack"], [])
            self.assertEqual(state["document_revision"], 3)

    def test_all_unresolved_cels_receive_learned_editable_bases(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), [
                image(["##", "##"]),
                image(["#....", ".#...", "..#..", "...#.", "....#"]),
            ])
            analyze_manifest(fixture.manifest, fixture.root, budget=1)
            target = fixture.root / "examples" / "manual.png"
            target.write_bytes(encode_png(image(["##", ".#"])))
            state = record_example(
                fixture.root / "metadata" / "state.json", "u0001", target, "A", "manual"
            )
            prediction = state["recommend_next"]["prediction"]
            self.assertEqual(state["recommend_next"]["mode"], "prediction")
            self.assertGreater(prediction["source_distance"], 0.050)
            self.assertEqual(state["predictions_ready"], 1)
            self.assertNotIn("contour-spline", prediction["method"])
            learned = prediction
            self.assertEqual(
                learned["confidence_basis"], "learned-position-independent-correction"
            )
            self.assertEqual(len(prediction["alternatives"]), 1)

    def test_bracketed_spline_renderer_is_preserved_offline_but_never_ranked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), [
                image(["##..", "##.."]),
                image([".##.", ".##."]),
                image(["..##", "..##"]),
            ])
            analyze_manifest(fixture.manifest, fixture.root, budget=1)
            left = fixture.root / "examples" / "left.png"
            right = fixture.root / "examples" / "right.png"
            left.write_bytes(encode_png(image(["##..", "##.."])))
            right.write_bytes(encode_png(image(["..##", "..##"])))
            record_example(fixture.root / "metadata" / "state.json", "u0001", left, "A", "manual")
            state = record_example(
                fixture.root / "metadata" / "state.json", "u0003", right, "A", "manual"
            )
            live_prediction = state["recommend_next"]["prediction"]
            self.assertEqual(state["recommend_next"]["id"], "u0002")
            self.assertTrue(all(
                "contour-spline" not in value["method"]
                for value in live_prediction["alternatives"]
            ))
            experimental = render_spline_candidate(
                state,
                1,
                OutputRoot(fixture.root, [fixture.source]),
                {"A": 1.0, "B": 1.0, "C": 0.5, "D": 0.0},
            )
            self.assertIsNotNone(experimental)
            assert experimental is not None
            self.assertEqual(experimental["method"], "contour-spline-between-finished-v1")
            self.assertEqual(experimental["supporting_example_ids"], ["u0001", "u0003"])
            self.assertEqual(experimental["spline_diagnostics"]["interpolation_amount"], 0.5)
            self.assertTrue(Path(experimental["target_png"]).is_file())

    def test_manual_results_add_retrospective_same_tag_base_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), [image(["##", "##"]), image([".#", "##"])])
            analyze_manifest(fixture.manifest, fixture.root, budget=1)
            first = fixture.root / "examples" / "first.png"
            second = fixture.root / "examples" / "second.png"
            first.write_bytes(encode_png(image(["##", ".#"])))
            second.write_bytes(encode_png(image([".#", "##"])))
            record_example(
                fixture.root / "metadata" / "state.json", "u0001", first, "A", "manual"
            )
            state = record_example(
                fixture.root / "metadata" / "state.json", "u0002", second, "A", "manual"
            )
            rows = [
                row for row in state["base_training_rows"]
                if row["target_id"] == "u0002" and row["contributor_id"] == "u0001"
            ]
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0]["temporal"])
            self.assertEqual(rows[0]["evidence"], "retrospective-counterfactual")

    def test_exact_target_consensus_and_prediction_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), [
                image(["##", "##"], color=(220, 80, 60, 255)),
                image(["##", "##"], color=(30, 170, 220, 255)),
                image(["##", "##"], color=(100, 220, 50, 255)),
                image(["##", "##"], color=(180, 70, 210, 255)),
            ])
            analyze_manifest(fixture.manifest, fixture.root, budget=1)
            shared = fixture.root / "examples" / "shared.png"
            shared.write_bytes(encode_png(image([".#", "##"], color=(80, 220, 100, 255))))
            record_example(fixture.root / "metadata" / "state.json", "u0001", shared, "A", "manual")
            shared_2 = fixture.root / "examples" / "shared2.png"
            shared_2.write_bytes(shared.read_bytes())
            state = record_example(fixture.root / "metadata" / "state.json", "u0002", shared_2, "A", "manual")
            prediction = state["recommend_next"]["prediction"]
            self.assertTrue(prediction["exact_target_consensus"])
            self.assertEqual(prediction["confidence_band"], "consensus")
            self.assertEqual(set(prediction["supporting_example_ids"]), {"u0001", "u0002"})
            rejected_id = state["recommend_next"]["id"]
            state = reject_prediction(
                fixture.root / "metadata" / "state.json", rejected_id,
                prediction["supporting_example_ids"], prediction["source_distance"], "consensus",
            )
            self.assertNotIn(rejected_id, state["examples"])
            self.assertEqual(state["completion"]["rejected_predictions"], 1)
            self.assertEqual(state["prediction_outcomes"]["total_predictions_rejected"], 1)
            self.assertTrue((fixture.root / "metadata" / "productivity_report.json").is_file())

    def test_accepted_prediction_cannot_amplify_itself_into_consensus(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), [
                image(["##", "##"], color=(220, 80, 60, 255)),
                image(["##", "##"], color=(30, 170, 220, 255)),
                image(["##", "##"], color=(100, 220, 50, 255)),
            ])
            analyze_manifest(fixture.manifest, fixture.root, budget=1)
            shared = fixture.root / "examples" / "shared.png"
            shared.write_bytes(encode_png(image([".#", "##"], color=(80, 220, 100, 255))))
            record_example(fixture.root / "metadata" / "state.json", "u0001", shared, "A", "manual")
            accepted = fixture.root / "examples" / "accepted.png"
            accepted.write_bytes(shared.read_bytes())
            state = record_example(
                fixture.root / "metadata" / "state.json", "u0002", accepted, "C",
                "prediction-accepted", trusted_examples_used=["u0001"],
                prediction_source_distance=0.01, prediction_confidence_band="high",
            )
            self.assertFalse(state["recommend_next"]["prediction"]["exact_target_consensus"])
            self.assertNotEqual(state["recommend_next"]["prediction"]["confidence_band"], "consensus")

    def test_failed_analysis_does_not_touch_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), [image(["##"])])
            before = snapshot(fixture.source)
            (fixture.root / "input" / "u0001.png").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                analyze_manifest(fixture.manifest, fixture.root)
            self.assertEqual(snapshot(fixture.source), before)
            self.assertFalse((fixture.root / "metadata" / "state.json").exists())

    def test_analysis_never_overwrites_an_existing_session_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), [image(["##", "##"]), image([".#", "##"])])
            analyze_manifest(fixture.manifest, fixture.root, budget=1)
            state_path = fixture.root / "metadata" / "state.json"
            before = state_path.read_bytes()
            with self.assertRaisesRegex(SafetyError, "refusing to overwrite"):
                analyze_manifest(fixture.manifest, fixture.root, budget=1)
            self.assertEqual(state_path.read_bytes(), before)

    def test_preworkspace_guard_rejects_source_timestamp_change(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory), [image(["##"])])
            stat = fixture.source.stat()
            os.utime(fixture.source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
            with self.assertRaises(SafetyError):
                analyze_manifest(fixture.manifest, fixture.root)
            self.assertFalse((fixture.root / "metadata" / "state.json").exists())

    def test_lua_frontend_contains_ownership_and_native_history_guards(self) -> None:
        lua = (Path(__file__).parents[1] / "skin_assistant.lua").read_text(encoding="utf-8")
        self.assertIn("isOwnedSessionLayer", lua)
        self.assertIn("Refusing to clear a layer without matching assistant ownership metadata", lua)
        self.assertIn("Finish Layer & Clean Temporary Layers", lua)
        self.assertIn("A verified temporary layer remained after deletion", lua)
        self.assertIn("local function liveLayerSet", lua)
        self.assertIn("local function withRecordLock", lua)
        self.assertIn('app.transaction("Skin Assistant: Record & Next"', lua)
        self.assertIn('app.events:on("aftercommand", onHistoryCommand)', lua)
        self.assertIn('if ev.name == "Undo"', lua)
        self.assertIn('elseif ev.name == "Redo"', lua)
        self.assertIn("Skin Assistant metadata could not follow Undo", lua)
        self.assertIn("Skin Assistant metadata could not follow Redo", lua)
        self.assertIn("findSourceLayerPath", lua)
        self.assertIn('marker.workspace_id .. "::source::" .. key', lua)
        self.assertIn("session_key=session.key", lua)
        self.assertIn("session_root=session.root", lua)
        self.assertIn("isOwnedSessionCel", lua)
        self.assertIn("not an assistant-generated or renamed result layer", lua)
        self.assertIn("no cels were removed", lua)
        self.assertNotIn("Remove results absent from Skin Assistant metadata", lua)
        self.assertNotIn("Keep Source (Manual Decision)", lua)
        self.assertIn("Start Manual Cels From Source", lua)
        self.assertIn("Result is blank", lua)
        self.assertNotIn("Reject Base / Start Clean", lua)
        self.assertNotIn("Try Another Base", lua)
        self.assertNotIn("Use Previous Finished Base", lua)
        self.assertNotIn("Use Next Finished Base", lua)
        self.assertNotIn("Undo Record", lua)
        self.assertNotIn("Redo Record", lua)
        self.assertNotIn("Show in Context", lua)
        self.assertNotIn("Session Metrics", lua)
        self.assertNotIn("Why This Cel?", lua)
        self.assertNotIn("context={", lua)
        self.assertNotIn("Save Checkpoint Now", lua)
        self.assertIn("ui_state.json", lua)
        self.assertNotIn("Last Record:", lua)
        self.assertIn('reference = "SA Ref"', lua)
        self.assertIn('edit = "SA Edit"', lua)
        self.assertIn('result = "SA Result"', lua)
        self.assertIn("placeWorkingLayersAboveSource", lua)
        self.assertIn("temporal-adjacent-copy-v1", lua)
        self.assertIn("session_id=session.id", lua)
        self.assertIn("image.bytes", lua)
        self.assertIn("isOwnedSessionCel(existing", lua)
        self.assertIn("resultCel.opacity = occurrence.cel_opacity", lua)
        self.assertIn("workspace.filename ~= marker.workspace_file", lua)
        self.assertIn("workspace:saveAs(marker.workspace_file)", lua)
        self.assertNotIn("app.command.SaveFile()", lua)
        self.assertIn("synchronizeRecordedResults", lua)
        self.assertIn("Pixel-Art Skin Assistant - Safe Start", lua)
        self.assertIn("C:\\\\Python313\\\\python.exe", lua)
        self.assertIn("os.execute returned", lua)
        self.assertIn("Backend message:", lua)
        self.assertIn("local key = hashImage(crop)", lua)
        self.assertIn('nextAvailableFile(app.fs.joinPath(session.root, "input"), id, ".png")', lua)
        self.assertNotIn("print(", lua)
        self.assertNotIn("source:saveAs", lua)
        self.assertNotIn("source:saveCopyAs", lua)


if __name__ == "__main__":
    unittest.main()
