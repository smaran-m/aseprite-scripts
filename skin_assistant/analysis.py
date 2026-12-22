from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import hashlib
import io
import math
import random
import statistics
from pathlib import Path
from typing import Any

from .descriptors import Descriptor, descriptor, effort_cost, image_distance, image_distance_fast
from .contours import best_translation_difference
from .png import RGBAImage, read_png
from .safeio import FileSnapshot, OutputRoot, SafetyError, assert_unchanged, load_json, snapshot


SCHEMA_VERSION = 1
TRUST_WEIGHTS = {"A": 1.0, "B": 1.0, "C": 0.5, "D": 0.0}
PREDICTION_HIGH_CONFIDENCE_THRESHOLD = 0.010
PREDICTION_REVIEW_THRESHOLD = 0.018
PREDICTION_DISTANCE_THRESHOLD = 0.050
RECOMMENDATION_SCHEMA_VERSION = 9
RETRIEVAL_COUNT = 5
BASE_TRAINING_SCHEMA_VERSION = 1
BASE_TRAINING_NATIVE_CANDIDATES = 3
BASE_ALTERNATIVE_COUNT = 5
UI_STATE_SCHEMA_VERSION = 2


def _ui_example(example: dict[str, Any]) -> dict[str, Any]:
    return {
        key: example[key]
        for key in ("tier", "target_png", "target_position", "generation_method")
        if key in example
    }


def _ui_history_example(example: dict[str, Any]) -> dict[str, Any]:
    return {
        key: example[key]
        for key in (
            "tier", "target_png", "target_position", "generation_method",
            "trusted_examples_used", "prediction_source_distance",
            "prediction_confidence_band", "prediction_target_png",
            "prediction_target_position",
        )
        if key in example
    }


def _ui_state(state: dict[str, Any]) -> dict[str, Any]:
    examples = state.get("examples", {})
    items = state.get("items", [])
    ids = [item["id"] for item in items]
    index = {item_id: position for position, item_id in enumerate(ids)}
    matrix = state.get("distance_matrix", [])
    adjacent_distances: dict[str, dict[str, float]] = {}
    eligible = {index[item_id] for item_id in examples if item_id in index}
    if matrix:
        for target_index, target_id in enumerate(ids):
            neighbors = _tag_adjacent_indices(items, target_index, eligible)
            if neighbors:
                adjacent_distances[target_id] = {
                    ids[neighbor]: round(float(matrix[target_index][neighbor]), 6)
                    for neighbor in sorted(neighbors, key=lambda value: ids[value])
                }

    activity = [
        {
            key: value[key]
            for key in ("unique_id", "recorded_at")
            if key in value
        }
        for value in state.get("activity_log", [])
    ]
    redo = []
    for value in state.get("redo_stack", []):
        entry = {
            key: value[key]
            for key in ("unique_id", "recorded_at")
            if key in value
        }
        if "example" in value:
            entry["example"] = _ui_history_example(value["example"])
        redo.append(entry)

    return {
        "ui_state_schema_version": UI_STATE_SCHEMA_VERSION,
        "workspace_id": state.get("workspace_id"),
        "semantic_layer": state.get("semantic_layer"),
        "recommendation_schema_version": state.get("recommendation_schema_version"),
        "completion": state.get("completion"),
        "retrieval_coverage": state.get("retrieval_coverage"),
        "coverage": state.get("coverage"),
        "predictions_ready": state.get("predictions_ready", 0),
        "consensus_predictions_ready": state.get("consensus_predictions_ready", 0),
        "prediction_outcomes": state.get("prediction_outcomes", {}),
        "base_training_summary": state.get("base_training_summary", {}),
        "recommend_next": state.get("recommend_next"),
        "retrieval": state.get("retrieval", {}),
        "examples": {item_id: _ui_example(value) for item_id, value in examples.items()},
        "activity_log": activity,
        "redo_stack": redo,
        "adjacent_source_distances": adjacent_distances,
    }


def _persist_state(
    output: OutputRoot,
    state: dict[str, Any],
    pair_diagnostics: dict[str, Any] | None = None,
) -> None:
    for item in state.get("items", []):
        for occurrence in item.get("occurrences", []):
            occurrence.pop("context", None)
    embedded = state.pop("pair_diagnostics", None)
    static_diagnostics = pair_diagnostics if pair_diagnostics is not None else embedded
    if static_diagnostics is not None:
        output.atomic_write_json_compact("metadata/pair_diagnostics.json", static_diagnostics)
    state["pair_diagnostics_file"] = str(output.resolve("metadata/pair_diagnostics.json"))
    output.atomic_write_json_compact("metadata/state.json", state)
    output.atomic_write_json_compact("metadata/ui_state.json", _ui_state(state))


def _confidence_band(distance: float) -> str:
    if distance <= PREDICTION_HIGH_CONFIDENCE_THRESHOLD:
        return "high"
    if distance <= PREDICTION_REVIEW_THRESHOLD:
        return "review"
    return "weak"


def _prediction_outcomes(state: dict[str, Any]) -> dict[str, Any]:
    ids = [item["id"] for item in state["items"]]
    index = {item_id: position for position, item_id in enumerate(ids)}
    matrix = state["distance_matrix"]
    bands: dict[str, dict[str, Any]] = {
        name: {
            "recorded": 0, "accepted": 0, "corrected": 0, "rejected": 0,
            "changed_pixels": [], "global_changed_pixels": [],
        }
        for name in ("high", "review", "weak", "consensus", "temporal", "spline")
    }
    for unique_id, example in state.get("examples", {}).items():
        method = example.get("generation_method", "")
        if not method.startswith("prediction"):
            continue
        contributors = example.get("trusted_examples_used", [])
        distance = example.get("prediction_source_distance")
        if distance is None and contributors and contributors[0] in index:
            distance = matrix[index[unique_id]][index[contributors[0]]]
        band = example.get("prediction_confidence_band") or _confidence_band(
            float(distance) if distance is not None else 1.0
        )
        if band not in bands:
            band = "weak"
        value = bands[band]
        value["recorded"] += 1
        value["accepted"] += int(example.get("tier") == "C")
        value["corrected"] += int(example.get("tier") == "B")
        diagnostics = example.get("correction_diagnostics", {})
        global_changed = diagnostics.get("global_pixel_correction", {}).get("total_changed")
        changed = diagnostics.get("position_independent_pixel_correction", {}).get("total_changed")
        if changed is None:
            changed = global_changed
        if changed is not None:
            value["changed_pixels"].append(int(changed))
        if global_changed is not None:
            value["global_changed_pixels"].append(int(global_changed))
    for rejection in state.get("rejection_log", []):
        band = rejection.get("confidence_band", "weak")
        if band not in bands:
            band = "weak"
        bands[band]["rejected"] += 1
    summarized: dict[str, dict[str, Any]] = {}
    for name, value in bands.items():
        changed_pixels = value.pop("changed_pixels")
        global_changed_pixels = value.pop("global_changed_pixels")
        reviewed = value["accepted"] + value["corrected"] + value["rejected"]
        summarized[name] = {
            **value,
            "reviewed": reviewed,
            "acceptance_rate": round(value["accepted"] / reviewed, 4) if reviewed else None,
            "median_changed_pixels_position_independent": statistics.median(changed_pixels) if changed_pixels else None,
            "median_changed_global_pixels": statistics.median(global_changed_pixels) if global_changed_pixels else None,
        }
    return {
        "bands": summarized,
        "total_predictions_recorded": sum(value["recorded"] for value in summarized.values()),
        "total_predictions_accepted": sum(value["accepted"] for value in summarized.values()),
        "total_predictions_corrected": sum(value["corrected"] for value in summarized.values()),
        "total_predictions_rejected": len(state.get("rejection_log", [])),
    }


@dataclass
class Item:
    id: str
    image: RGBAImage
    descriptor: Descriptor
    source_png: str
    source_hash: str
    occurrences: list[dict[str, Any]]
    bbox: dict[str, int]

    @property
    def frequency(self) -> int:
        return len(self.occurrences)

    @property
    def first_frame(self) -> int:
        return min(int(occurrence["frame"]) for occurrence in self.occurrences)


def pixel_hash(image: RGBAImage) -> str:
    digest = hashlib.sha256()
    digest.update(image.width.to_bytes(4, "big"))
    digest.update(image.height.to_bytes(4, "big"))
    digest.update(image.pixels)
    return digest.hexdigest()


def deduplicate_entries(entries: list[dict[str, Any]], root: OutputRoot) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for entry in sorted(entries, key=lambda value: int(value["frame"])):
        path = root.assert_contains(entry["source_png"])
        image = read_png(path)
        key = pixel_hash(image)
        if key not in groups:
            order.append(key)
            groups[key] = {
                "id": f"u{len(order):04d}",
                "source_png": str(path),
                "source_hash": key,
                "bbox": dict(entry["bbox"]),
                "occurrences": [],
            }
        groups[key]["occurrences"].append(
            {
                "frame": int(entry["frame"]),
                "position": dict(entry["position"]),
                "tag": entry.get("tag"),
                "context": entry.get("context", {}),
            }
        )
    return [groups[key] for key in order]


def _load_items(manifest: dict[str, Any], root: OutputRoot) -> list[Item]:
    raw = manifest.get("unique_cels")
    if raw is None:
        raw = deduplicate_entries(manifest.get("cels", []), root)
    items: list[Item] = []
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    for entry in raw:
        item_id = str(entry["id"])
        if item_id in seen_ids:
            raise ValueError(f"duplicate unique-cel ID: {item_id}")
        source_path = root.assert_contains(entry["source_png"])
        image = read_png(source_path)
        digest = pixel_hash(image)
        if digest in seen_hashes:
            raise ValueError("manifest contains duplicate images in separate unique-cel groups")
        if entry.get("source_hash") and entry["source_hash"] != digest:
            raise ValueError(f"source crop hash mismatch for {item_id}")
        occurrences = list(entry.get("occurrences", []))
        if not occurrences:
            raise ValueError(f"unique cel {item_id} has no occurrences")
        items.append(
            Item(
                id=item_id,
                image=image,
                descriptor=descriptor(image),
                source_png=str(source_path),
                source_hash=digest,
                occurrences=occurrences,
                bbox={key: int(value) for key, value in entry["bbox"].items()},
            )
        )
        seen_ids.add(item_id)
        seen_hashes.add(digest)
    if not items:
        raise ValueError("selected layer contains no non-empty cels")
    return sorted(items, key=lambda item: (item.first_frame, item.id))


def _distance_matrix(items: list[Item]) -> tuple[list[list[float]], dict[str, dict[str, Any]]]:
    count = len(items)
    matrix = [[0.0] * count for _ in range(count)]
    diagnostics: dict[str, dict[str, Any]] = {}
    for left in range(count):
        for right in range(left + 1, count):
            distance, details = image_distance_fast(items[left].image, items[right].image)
            matrix[left][right] = matrix[right][left] = distance
            diagnostics[f"{items[left].id}|{items[right].id}"] = {
                "distance": round(distance, 6),
                **details,
            }
    return matrix, diagnostics


def _chronological_uniform(items: list[Item], budget: int) -> list[int]:
    count = len(items)
    if budget >= count:
        return list(range(count))
    if budget == 1:
        return [count // 2]
    return sorted({round(i * (count - 1) / (budget - 1)) for i in range(budget)})


def _kcenter(matrix: list[list[float]], budget: int, allowed: list[int] | None = None) -> list[int]:
    pool = allowed or list(range(len(matrix)))
    if not pool or budget <= 0:
        return []
    first = min(pool, key=lambda candidate: sum(matrix[candidate][other] for other in pool))
    selected = [first]
    while len(selected) < min(budget, len(pool)):
        selected.append(max((i for i in pool if i not in selected), key=lambda i: min(matrix[i][s] for s in selected)))
    return selected


def _kmedoids(matrix: list[list[float]], budget: int) -> list[int]:
    medoids = _kcenter(matrix, budget)
    for _ in range(20):
        clusters = {medoid: [] for medoid in medoids}
        for item in range(len(matrix)):
            nearest = min(medoids, key=lambda medoid: (matrix[item][medoid], medoid))
            clusters[nearest].append(item)
        updated = [
            min(members, key=lambda candidate: (sum(matrix[candidate][other] for other in members), candidate))
            for members in clusters.values()
            if members
        ]
        if updated == medoids:
            break
        medoids = updated
    return medoids


def _coverage_threshold(matrix: list[list[float]]) -> float:
    distances = sorted(matrix[i][j] for i in range(len(matrix)) for j in range(i + 1, len(matrix)) if matrix[i][j] > 0)
    if not distances:
        return 0.0
    lower_quartile = distances[max(0, round((len(distances) - 1) * 0.25))]
    return round(min(0.42, max(0.12, lower_quartile * 1.35)), 6)


def _coverage_select(
    items: list[Item],
    matrix: list[list[float]],
    budget: int,
    excluded: set[int] | None = None,
    seed_weights: dict[int, float] | None = None,
) -> tuple[list[int], list[dict[str, Any]], float]:
    excluded = excluded or set()
    seed_weights = seed_weights or {index: 1.0 for index in excluded}
    candidates = [i for i in range(len(items)) if i not in excluded]
    threshold = _coverage_threshold(matrix)
    selected: list[int] = []
    explanations: list[dict[str, Any]] = []
    best_distance = [
        min((min(1.0, matrix[i][s] / max(seed_weights.get(s, 1.0), 1e-9)) for s in excluded), default=1.0)
        for i in range(len(items))
    ]
    while candidates and len(selected) < budget:
        def score(candidate: int) -> tuple[float, int, int]:
            gain = 0.0
            helped = 0
            for target in candidates:
                distance = matrix[candidate][target]
                if distance <= threshold and distance < best_distance[target]:
                    gain += items[target].frequency * max(0.05, 1.0 - distance / max(threshold, 1e-9))
                    helped += items[target].frequency
            value = gain / (effort_cost(items[candidate].descriptor) ** 0.35)
            return value, helped, -items[candidate].first_frame

        choice = max(candidates, key=score)
        value, helped, _ = score(choice)
        covered = [
            items[target].id
            for target in candidates
            if matrix[choice][target] <= threshold and matrix[choice][target] < best_distance[target]
        ]
        explanations.append(
            {
                "id": items[choice].id,
                "score": round(value, 6),
                "newly_covered_unique_cels": covered,
                "newly_covered_occurrences": helped,
                "estimated_artist_cost": round(effort_cost(items[choice].descriptor), 3),
                "reason": f"covers {len(covered)} unresolved drawing(s) / {helped} occurrence(s) within native-grid distance {threshold:.3f}",
            }
        )
        selected.append(choice)
        candidates.remove(choice)
        for target in range(len(items)):
            best_distance[target] = min(best_distance[target], matrix[choice][target])
    return selected, explanations, threshold


def _coverage_summary(items: list[Item], matrix: list[list[float]], trusted: set[int], threshold: float) -> dict[str, Any]:
    covered: list[int] = []
    for item in range(len(items)):
        if item in trusted or (trusted and min(matrix[item][example] for example in trusted) <= threshold):
            covered.append(item)
    return {
        "trusted_unique_cels": len(trusted),
        "covered_unique_cels": len(covered),
        "total_unique_cels": len(items),
        "covered_occurrences": sum(items[i].frequency for i in covered),
        "total_occurrences": sum(item.frequency for item in items),
        "coverage_threshold": threshold,
    }


def _tag_adjacent_indices(
    items: list[dict[str, Any]],
    target_index: int,
    eligible: set[int],
) -> set[int]:
    frame_owner = {
        int(occurrence["frame"]): (index, occurrence.get("tag"))
        for index, item in enumerate(items)
        for occurrence in item["occurrences"]
    }
    result: set[int] = set()
    for occurrence in items[target_index]["occurrences"]:
        tag = occurrence.get("tag")
        if not tag:
            continue
        frame = int(occurrence["frame"])
        for neighbor_frame in (frame - 1, frame + 1):
            neighbor = frame_owner.get(neighbor_frame)
            if neighbor and neighbor[1] == tag and neighbor[0] in eligible:
                result.add(neighbor[0])
    return result


def _base_candidate_indices(
    items: list[dict[str, Any]],
    matrix: list[list[float]],
    ids: list[str],
    target_index: int,
    trusted_weights: dict[int, float],
    rejected_pairs: set[tuple[str, str]] | None = None,
    native_count: int = RETRIEVAL_COUNT,
) -> list[tuple[int, bool]]:
    rejected_pairs = rejected_pairs or set()
    trusted = set(trusted_weights)
    temporal = _tag_adjacent_indices(items, target_index, trusted)
    native = [
        candidate
        for candidate in sorted(
            trusted,
            key=lambda candidate: (
                matrix[target_index][candidate] / trusted_weights[candidate], ids[candidate]
            ),
        )
        if (ids[target_index], ids[candidate]) not in rejected_pairs
    ][:native_count]
    ordered = list(native)
    ordered.extend(sorted(
        (
            candidate for candidate in temporal
            if candidate not in ordered
            and (ids[target_index], ids[candidate]) not in rejected_pairs
        ),
        key=lambda candidate: (matrix[target_index][candidate], ids[candidate]),
    ))
    return [(candidate, candidate in temporal) for candidate in ordered]


def _estimate_correction_pixels(
    rows: list[dict[str, Any]],
    source_distance: float,
    temporal: bool,
) -> tuple[float, int]:
    if not rows:
        return 100.0, 0
    compatible = [row for row in rows if bool(row.get("temporal")) == temporal]
    pool = compatible if len(compatible) >= 5 else rows
    nearest = sorted(
        pool,
        key=lambda row: (
            abs(float(row["source_distance"]) - source_distance)
            + (0.0 if bool(row.get("temporal")) == temporal else 0.08),
            int(row["changed_pixels"]),
        ),
    )[:15]
    return float(statistics.median(int(row["changed_pixels"]) for row in nearest)), len(nearest)


def _effort_confidence(expected_correction: float, evidence_count: int) -> str:
    if evidence_count < 3:
        return "weak"
    if expected_correction <= 20:
        return "high"
    if expected_correction <= 60:
        return "review"
    return "weak"


def _ensure_document_history(state: dict[str, Any]) -> None:
    if "document_revision" not in state:
        baseline = len(state.get("activity_log", []))
        state["document_revision"] = baseline
    state.setdefault("redo_stack", [])
    state.pop("checkpoint_document_revision", None)
    state.pop("checkpoint_recorded_at", None)


def _prediction_record_row(
    state: dict[str, Any],
    unique_id: str,
) -> dict[str, Any] | None:
    example = state.get("examples", {}).get(unique_id)
    if not example:
        return None
    contributors = example.get("trusted_examples_used", [])
    diagnostics = example.get("correction_diagnostics", {})
    changed = diagnostics.get("position_independent_pixel_correction", {}).get("total_changed")
    if not contributors or changed is None:
        return None
    ids = [item["id"] for item in state["items"]]
    index = {value: position for position, value in enumerate(ids)}
    contributor = contributors[0]
    if unique_id not in index or contributor not in index:
        return None
    distance = state["distance_matrix"][index[unique_id]][index[contributor]]
    return {
        "target_id": unique_id,
        "contributor_id": contributor,
        "source_distance": round(float(distance), 6),
        "temporal": "temporal" in example.get("generation_method", ""),
        "changed_pixels": int(changed),
        "evidence": "observed-edit",
    }


def _refresh_recommendations(state: dict[str, Any]) -> None:
    state.pop("spline_prototype_status", None)
    items_meta = state["items"]
    ids = [item["id"] for item in items_meta]
    matrix = state["distance_matrix"]
    examples = state.get("examples", {})
    trusted_weights = {
        index: TRUST_WEIGHTS[examples[item_id]["tier"]]
        for index, item_id in enumerate(ids)
        if item_id in examples and TRUST_WEIGHTS[examples[item_id]["tier"]] > 0
    }
    trusted = set(trusted_weights)
    threshold = float(state.get("coverage_threshold", _coverage_threshold(matrix)))
    state["recommendation_schema_version"] = RECOMMENDATION_SCHEMA_VERSION
    state["prediction_distance_threshold"] = PREDICTION_DISTANCE_THRESHOLD
    state["prediction_high_confidence_threshold"] = PREDICTION_HIGH_CONFIDENCE_THRESHOLD
    state["prediction_review_threshold"] = PREDICTION_REVIEW_THRESHOLD
    state["retrieval_coverage"] = _coverage_summary_meta(items_meta, matrix, trusted_weights, threshold)
    state["coverage"] = dict(state["retrieval_coverage"])
    completed = set(trusted)
    state["completion"] = {
        "completed_unique_cels": len(completed),
        "total_unique_cels": len(items_meta),
        "completed_occurrences": sum(items_meta[index]["frequency"] for index in completed),
        "total_occurrences": sum(item["frequency"] for item in items_meta),
        "manual_examples": sum(
            1 for value in examples.values() if value["tier"] in ("A", "B")
        ),
        "accepted_predictions": sum(
            1 for value in examples.values() if value["tier"] == "C"
        ),
        "rejected_predictions": len(state.get("rejection_log", [])),
    }
    outcomes = _prediction_outcomes(state)
    state["prediction_outcomes"] = outcomes
    retrieval: dict[str, list[dict[str, Any]]] = {}
    for index, item_id in enumerate(ids):
        if index in trusted:
            continue
        nearest = sorted(
            trusted,
            key=lambda candidate: (matrix[index][candidate] / trusted_weights[candidate], ids[candidate]),
        )[:RETRIEVAL_COUNT]
        retrieval[item_id] = [
            {
                "example_id": ids[candidate],
                "distance": round(matrix[index][candidate], 6),
                "trust_adjusted_distance": round(min(1.0, matrix[index][candidate] / trusted_weights[candidate]), 6),
                "tier": examples[ids[candidate]]["tier"],
                "target_png": examples[ids[candidate]]["target_png"],
                "target_hash": examples[ids[candidate]]["target_hash"],
                "source_png": items_meta[candidate]["source_png"],
                "source_frame": items_meta[candidate]["first_frame"],
                "generation_method": examples[ids[candidate]].get("generation_method", "unknown"),
            }
            for candidate in nearest
        ]
    state["retrieval"] = retrieval

    unresolved = [index for index in range(len(items_meta)) if index not in completed]
    rejected_pairs = {
        (value.get("unique_id"), example_id)
        for value in state.get("rejection_log", [])
        for example_id in value.get("trusted_examples_used", [])
    }
    training_rows = state.get("base_training_rows", [])
    predictable: list[dict[str, Any]] = []
    recommendations_by_id: dict[str, dict[str, Any]] = {}
    for index in unresolved:
        if not trusted:
            continue
        candidates = _base_candidate_indices(
            items_meta, matrix, ids, index, trusted_weights, rejected_pairs,
            native_count=BASE_ALTERNATIVE_COUNT,
        )
        if not candidates:
            continue
        by_target: dict[str, list[int]] = {}
        for candidate, _ in candidates:
            by_target.setdefault(examples[ids[candidate]]["target_hash"], []).append(candidate)
        consensus_groups = [
            [member for member in members if examples[ids[member]].get("tier") in {"A", "B"}]
            for members in by_target.values()
        ]
        consensus_groups = [members for members in consensus_groups if len(members) >= 2]
        options: list[dict[str, Any]] = []
        if consensus_groups:
            support = min(
                consensus_groups,
                key=lambda members: (-len(members), sum(matrix[index][value] for value in members), ids[min(members)]),
            )
            example = min(support, key=lambda candidate: (matrix[index][candidate], ids[candidate]))
            distance = float(matrix[index][example])
            historical = outcomes["bands"]["consensus"]["median_changed_pixels_position_independent"]
            expected = float(historical if historical is not None else 5.0)
            supporting_ids = [ids[value] for value in support]
            options.append({
                "method": "whole-cel-exact-consensus-v1",
                "example_id": ids[example],
                "supporting_example_ids": supporting_ids,
                "source_distance": round(distance, 6),
                "confidence_band": "consensus",
                "confidence_basis": "exact-target-agreement",
                "estimated_correction_pixels": round(expected, 2),
                "evidence_count": int(outcomes["bands"]["consensus"]["recorded"]),
                "exact_target_consensus": True,
                "target_png": examples[ids[example]]["target_png"],
                "position_policy": "center-target-on-current-source-bbox",
                "reason": (
                    f"exact target consensus from {len(supporting_ids)} independently finished examples; "
                    f"nearest source distance {distance:.4f}"
                ),
            })
        for example, temporal in candidates:
            distance = float(matrix[index][example])
            expected, evidence_count = _estimate_correction_pixels(training_rows, distance, temporal)
            confidence = _effort_confidence(expected, evidence_count)
            example_id = ids[example]
            method = "temporal-adjacent-copy-v1" if temporal else "whole-cel-learned-base-v1"
            source_kind = "same-tag adjacent" if temporal else "finished"
            options.append({
                "method": method,
                "example_id": example_id,
                "supporting_example_ids": [example_id],
                "source_distance": round(distance, 6),
                "confidence_band": confidence,
                "confidence_basis": "learned-position-independent-correction",
                "estimated_correction_pixels": round(expected, 2),
                "evidence_count": evidence_count,
                "exact_target_consensus": False,
                "target_png": examples[example_id]["target_png"],
                "position_policy": "center-target-on-current-source-bbox",
                "reason": (
                    f"editable {source_kind} base from {example_id}; source distance {distance:.4f}, "
                    f"learned median correction {expected:.0f} pixel(s) from {evidence_count} comparable result(s)"
                ),
            })
        options.sort(key=lambda value: (
            not value["exact_target_consensus"],
            float(value["estimated_correction_pixels"]),
            float(value["source_distance"]),
            value["example_id"],
        ))
        distinct: list[dict[str, Any]] = []
        seen = set()
        for option in options:
            target_hash = examples[option["example_id"]]["target_hash"]
            if target_hash in seen:
                continue
            seen.add(target_hash)
            distinct.append(option)
            if len(distinct) >= BASE_ALTERNATIVE_COUNT:
                break
        options = distinct
        top = options[0]
        prediction = {**top, "alternatives": options}
        recommendation = {
            "id": ids[index],
            "mode": "prediction",
            "score": round(
                items_meta[index]["frequency"]
                / (1.0 + float(top["estimated_correction_pixels"]) / 100.0),
                6,
            ),
            "newly_covered_unique_cels": [ids[index]],
            "newly_covered_occurrences": items_meta[index]["frequency"],
            "estimated_artist_cost": float(top["estimated_correction_pixels"]),
            "reason": top["reason"],
            "prediction": prediction,
        }
        recommendations_by_id[ids[index]] = recommendation
        predictable.append({
            "index": index,
            "recommendation": recommendation,
        })
    state["predictions_ready"] = len(predictable)
    state["consensus_predictions_ready"] = sum(
        value["recommendation"]["prediction"]["confidence_band"] == "consensus"
        for value in predictable
    )
    state["prediction_outcomes"]["predictions_ready"] = len(predictable)
    state["prediction_outcomes"]["consensus_predictions_ready"] = state["consensus_predictions_ready"]
    state["base_recommendations"] = recommendations_by_id
    state["base_training_summary"] = {
        "schema_version": state.get("base_training_schema_version", 0),
        "rows": len(training_rows),
        "observed_rows": sum(row.get("evidence") == "observed-edit" for row in training_rows),
        "retrospective_rows": sum(row.get("evidence") == "retrospective-counterfactual" for row in training_rows),
    }

    if predictable:
        choice = max(
            predictable,
            key=lambda value: (
                value["recommendation"]["prediction"]["confidence_band"] == "consensus",
                value["recommendation"]["score"],
                -value["recommendation"]["prediction"]["source_distance"],
                -items_meta[value["index"]]["first_frame"],
            ),
        )
        state["recommend_next"] = choice["recommendation"]
        state["recommendation_queue"] = [choice["recommendation"]["id"]]
        return

    if not unresolved:
        state["recommend_next"] = None
        state["recommendation_queue"] = []
        return

    adapters = [_MetadataItem(item) for item in items_meta]
    current_distance = [
        min((matrix[index][example] / trusted_weights[example] for example in trusted), default=1.0)
        for index in range(len(items_meta))
    ]

    def manual_value(candidate: int) -> tuple[float, int, int]:
        helped = [
            target for target in unresolved
            if matrix[candidate][target] <= PREDICTION_DISTANCE_THRESHOLD
            and current_distance[target] > PREDICTION_DISTANCE_THRESHOLD
        ]
        gain = sum(
            items_meta[target]["frequency"]
            * max(0.05, 1.0 - matrix[candidate][target] / PREDICTION_DISTANCE_THRESHOLD)
            for target in helped
        )
        score = gain / (effort_cost(adapters[candidate].descriptor) ** 0.35)
        return score, sum(items_meta[target]["frequency"] for target in helped), -items_meta[candidate]["first_frame"]

    candidate = max(unresolved, key=manual_value)
    score, helped_occurrences, _ = manual_value(candidate)
    helped_ids = [
        ids[target] for target in unresolved
        if matrix[candidate][target] <= PREDICTION_DISTANCE_THRESHOLD
        and current_distance[target] > PREDICTION_DISTANCE_THRESHOLD
    ]
    nearest_text = "none yet"
    if trusted:
        nearest = min(trusted, key=lambda example: matrix[candidate][example])
        nearest_text = f"{matrix[candidate][nearest]:.4f} to {ids[nearest]}"
    state["recommend_next"] = {
        "id": ids[candidate],
        "mode": "manual",
        "score": round(score, 6),
        "newly_covered_unique_cels": helped_ids,
        "newly_covered_occurrences": helped_occurrences,
        "estimated_artist_cost": round(effort_cost(adapters[candidate].descriptor), 3),
        "reason": f"manual example can unlock {len(helped_ids)} editable preview(s); nearest trusted source is {nearest_text}",
    }
    state["recommendation_queue"] = [ids[candidate]]


class _MetadataItem:
    def __init__(self, value: dict[str, Any]) -> None:
        self.id = value["id"]
        self.frequency = value["frequency"]
        self.first_frame = value["first_frame"]
        self.descriptor = Descriptor(**value["descriptor"])


def _coverage_summary_meta(items: list[dict[str, Any]], matrix: list[list[float]], trusted_weights: dict[int, float], threshold: float) -> dict[str, Any]:
    trusted = set(trusted_weights)
    covered = [
        i for i in range(len(items))
        if i in trusted or (
            trusted and min(matrix[i][example] / trusted_weights[example] for example in trusted) <= threshold
        )
    ]
    return {
        "trusted_unique_cels": len(trusted),
        "covered_unique_cels": len(covered),
        "total_unique_cels": len(items),
        "covered_occurrences": sum(items[i]["frequency"] for i in covered),
        "total_occurrences": sum(item["frequency"] for item in items),
        "coverage_threshold": threshold,
    }


def analyze_manifest(manifest_path: str | Path, output_dir: str | Path, budget: int = 8) -> dict[str, Any]:
    manifest = load_json(manifest_path)
    if int(manifest.get("schema_version", 0)) != SCHEMA_VERSION:
        raise ValueError("unsupported manifest schema")
    source_path = Path(manifest["source_asset"]["path"]).resolve(strict=True)
    output = OutputRoot(output_dir, [source_path])
    existing_state_path = output.resolve("metadata/state.json")
    if existing_state_path.is_file():
        raise SafetyError(
            "analysis state already exists in this session root; refusing to overwrite it"
        )
    guard_path = output.resolve("metadata/source_guard.json")
    if not guard_path.is_file():
        raise SafetyError("source guard is missing; snapshot the source before creating a workspace")
    guard = load_json(guard_path)
    source_before = FileSnapshot(
        str(Path(guard["path"]).resolve(strict=True)),
        str(guard["sha256"]),
        int(guard["size"]),
        int(guard["mtime_ns"]),
    )
    if Path(source_before.path) != source_path:
        raise SafetyError("source guard path does not match manifest source")
    assert_unchanged(source_before)
    workspace_file = Path(manifest["workspace_file"]).resolve(strict=True)
    if workspace_file == source_path:
        raise SafetyError("workspace file must not equal the source asset")
    output.assert_contains(manifest_path)
    assistant_ancestor = next(
        (parent for parent in (output.root, *output.root.parents) if parent.name == ".skin-assistant"),
        None,
    )
    if assistant_ancestor is None:
        raise SafetyError("output directory is not inside a .skin-assistant workspace")
    workspace_root = assistant_ancestor.parent
    try:
        workspace_file.relative_to(workspace_root)
    except ValueError as exc:
        raise SafetyError("workspace file is outside its designated skin_work directory") from exc

    items = _load_items(manifest, output)
    matrix, pair_diagnostics = _distance_matrix(items)
    effective_budget = max(1, min(int(budget), len(items)))
    coverage_indices, coverage_reasons, threshold = _coverage_select(items, matrix, effective_budget)
    rng = random.Random(0)
    random_indices = sorted(rng.sample(range(len(items)), effective_budget))
    selections = {
        "chronological_uniform": [items[i].id for i in _chronological_uniform(items, effective_budget)],
        "random_seed_0": [items[i].id for i in random_indices],
        "clustering_medoids": [items[i].id for i in _kmedoids(matrix, effective_budget)],
        "farthest_point_kcenter": [items[i].id for i in _kcenter(matrix, effective_budget)],
        "expected_coverage": [items[i].id for i in coverage_indices],
    }
    state: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "workspace_id": manifest["workspace_id"],
        "source_asset": {
            "path": source_before.path,
            "sha256": source_before.sha256,
            "size": source_before.size,
            "mtime_ns": source_before.mtime_ns,
        },
        "workspace_file": str(workspace_file),
        "semantic_layer": manifest["semantic_layer"],
        "items": [
            {
                "id": item.id,
                "source_png": item.source_png,
                "source_hash": item.source_hash,
                "bbox": item.bbox,
                "occurrences": [
                    {key: value for key, value in occurrence.items() if key != "context"}
                    for occurrence in item.occurrences
                ],
                "frequency": item.frequency,
                "first_frame": item.first_frame,
                "descriptor": item.descriptor.as_json(),
            }
            for item in items
        ],
        "distance_matrix": [[round(value, 6) for value in row] for row in matrix],
        "selection_budget": effective_budget,
        "selection_methods": selections,
        "selection_diagnostics": coverage_reasons,
        "coverage_threshold": threshold,
        "examples": {},
        "activity_log": [],
        "redo_stack": [],
        "document_revision": 0,
        "base_training_schema_version": BASE_TRAINING_SCHEMA_VERSION,
        "base_training_rows": [],
    }
    _refresh_recommendations(state)
    _persist_state(output, state, pair_diagnostics)
    output.atomic_write_json(
        "metadata/diagnostics.json",
        {
            "selection_methods": selections,
            "selection_diagnostics": coverage_reasons,
            "coverage": state["coverage"],
        },
    )
    assert_unchanged(source_before)
    return state


def _opaque_global_pixels(image: RGBAImage, position: dict[str, int]) -> dict[tuple[int, int], bytes]:
    result: dict[tuple[int, int], bytes] = {}
    for y in range(image.height):
        for x in range(image.width):
            offset = (y * image.width + x) * 4
            color = image.pixels[offset : offset + 4]
            if color[3] > 0:
                result[(int(position["x"]) + x, int(position["y"]) + y)] = color
    return result


def _correction_diagnostics(
    output: OutputRoot,
    item: dict[str, Any],
    example: dict[str, Any],
    examples: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    target_image = read_png(output.assert_contains(example["target_png"]))
    source_image = read_png(output.assert_contains(item["source_png"]))
    source_bbox = item["bbox"]
    predicted_position = {
        "x": int(source_bbox["x"]) + math.floor((int(source_bbox["width"]) - target_image.width) / 2 + 0.5),
        "y": int(source_bbox["y"]) + math.floor((int(source_bbox["height"]) - target_image.height) / 2 + 0.5),
    }
    actual_position = example["target_position"]
    diagnostics: dict[str, Any] = {
        "target_width": target_image.width,
        "target_height": target_image.height,
        "center_alignment_correction": {
            "x": int(actual_position["x"]) - predicted_position["x"],
            "y": int(actual_position["y"]) - predicted_position["y"],
        },
    }
    source_pixels = _opaque_global_pixels(source_image, {"x": 0, "y": 0})
    final_local_pixels = _opaque_global_pixels(target_image, {"x": 0, "y": 0})
    source_shape = {point: b"\xff\xff\xff\xff" for point in source_pixels}
    final_shape = {point: b"\xff\xff\xff\xff" for point in final_local_pixels}
    diagnostics["source_to_final"] = {
        "position_independent_rgba_change": best_translation_difference(
            source_pixels, final_local_pixels
        ),
        "position_independent_shape_change": best_translation_difference(
            source_shape, final_shape
        ),
    }
    contributors = example.get("trusted_examples_used", [])
    if contributors and contributors[0] in examples:
        contributor_id = contributors[0]
        prediction_path = example.get("prediction_target_png") or examples[contributor_id]["target_png"]
        prediction_image = read_png(output.assert_contains(prediction_path))
        stored_prediction_position = example.get("prediction_target_position")
        prediction_position = stored_prediction_position or {
            "x": int(source_bbox["x"]) + math.floor((int(source_bbox["width"]) - prediction_image.width) / 2 + 0.5),
            "y": int(source_bbox["y"]) + math.floor((int(source_bbox["height"]) - prediction_image.height) / 2 + 0.5),
        }
        analogy_distance, analogy_details = image_distance(target_image, prediction_image)
        predicted_pixels = _opaque_global_pixels(prediction_image, prediction_position)
        final_pixels = _opaque_global_pixels(target_image, actual_position)
        coordinates = predicted_pixels.keys() | final_pixels.keys()
        added = sum(point not in predicted_pixels for point in coordinates if point in final_pixels)
        removed = sum(point not in final_pixels for point in coordinates if point in predicted_pixels)
        recolored = sum(
            point in predicted_pixels and point in final_pixels and predicted_pixels[point] != final_pixels[point]
            for point in coordinates
        )
        diagnostics.update({
            "contributor_id": contributor_id,
            "prediction_base_png": str(prediction_path),
            "exact_target_bitmap": pixel_hash(target_image) == pixel_hash(prediction_image),
            "target_analogy_distance": round(analogy_distance, 6),
            "target_analogy_details": analogy_details,
            "predicted_position": {
                "x": int(prediction_position["x"]), "y": int(prediction_position["y"]),
            },
            "final_position": {"x": int(actual_position["x"]), "y": int(actual_position["y"])},
            "global_pixel_correction": {
                "added": added,
                "removed": removed,
                "recolored": recolored,
                "total_changed": added + removed + recolored,
            },
            "position_independent_pixel_correction": best_translation_difference(
                _opaque_global_pixels(prediction_image, {"x": 0, "y": 0}),
                final_local_pixels,
            ),
        })
        prediction_shape = {
            point: b"\xff\xff\xff\xff"
            for point in _opaque_global_pixels(prediction_image, {"x": 0, "y": 0})
        }
        diagnostics["prediction_to_final_shape_change"] = best_translation_difference(
            prediction_shape, final_shape
        )
    return diagnostics


def _counterfactual_training_rows(
    output: OutputRoot,
    state: dict[str, Any],
    unique_id: str,
    prior_ids: set[str],
    image_cache: dict[str, RGBAImage] | None = None,
) -> list[dict[str, Any]]:
    examples = state.get("examples", {})
    ids = [item["id"] for item in state["items"]]
    index = {value: position for position, value in enumerate(ids)}
    if unique_id not in index or unique_id not in examples:
        return []
    trusted_weights = {
        index[value]: TRUST_WEIGHTS[examples[value]["tier"]]
        for value in prior_ids
        if value in index and value in examples and TRUST_WEIGHTS[examples[value]["tier"]] > 0
    }
    if not trusted_weights:
        return []
    candidates = _base_candidate_indices(
        state["items"], state["distance_matrix"], ids, index[unique_id], trusted_weights,
        native_count=BASE_TRAINING_NATIVE_CANDIDATES,
    )
    image_cache = image_cache if image_cache is not None else {}

    def target_image(value: str) -> RGBAImage:
        if value not in image_cache:
            image_cache[value] = read_png(output.assert_contains(examples[value]["target_png"]))
        return image_cache[value]

    final_pixels = _opaque_global_pixels(target_image(unique_id), {"x": 0, "y": 0})
    rows = []
    for contributor_index, temporal in candidates:
        contributor_id = ids[contributor_index]
        predicted = _opaque_global_pixels(target_image(contributor_id), {"x": 0, "y": 0})
        difference = best_translation_difference(predicted, final_pixels)
        rows.append({
            "target_id": unique_id,
            "contributor_id": contributor_id,
            "source_distance": round(
                float(state["distance_matrix"][index[unique_id]][contributor_index]), 6
            ),
            "temporal": temporal,
            "changed_pixels": int(difference["total_changed"]),
            "evidence": "retrospective-counterfactual",
        })
    return rows


def _rebuild_base_training_rows(output: OutputRoot, state: dict[str, Any]) -> None:
    examples = state.get("examples", {})
    rows: list[dict[str, Any]] = []
    prior: set[str] = set()
    image_cache: dict[str, RGBAImage] = {}
    for activity in state.get("activity_log", []):
        unique_id = activity.get("unique_id")
        example = examples.get(unique_id)
        if not example:
            continue
        observed = _prediction_record_row(state, unique_id)
        if observed is not None:
            rows.append(observed)
        elif example.get("generation_method") == "manual":
            rows.extend(_counterfactual_training_rows(
                output, state, unique_id, prior, image_cache
            ))
        if TRUST_WEIGHTS.get(example.get("tier"), 0.0) > 0:
            prior.add(unique_id)
    state["base_training_rows"] = rows
    state["base_training_schema_version"] = BASE_TRAINING_SCHEMA_VERSION


def _append_base_training_rows(output: OutputRoot, state: dict[str, Any], unique_id: str) -> None:
    if state.get("base_training_schema_version") != BASE_TRAINING_SCHEMA_VERSION:
        _rebuild_base_training_rows(output, state)
        return
    state["base_training_rows"] = [
        row for row in state.get("base_training_rows", []) if row.get("target_id") != unique_id
    ]
    observed = _prediction_record_row(state, unique_id)
    if observed is not None:
        state["base_training_rows"].append(observed)
        return
    example = state.get("examples", {}).get(unique_id)
    if not example or example.get("generation_method") != "manual":
        return
    prior = set()
    for activity in state.get("activity_log", []):
        value = activity.get("unique_id")
        if value == unique_id:
            break
        candidate = state.get("examples", {}).get(value)
        if candidate and TRUST_WEIGHTS.get(candidate.get("tier"), 0.0) > 0:
            prior.add(value)
    state["base_training_rows"].extend(
        _counterfactual_training_rows(output, state, unique_id, prior)
    )


def _remove_base_training_rows(state: dict[str, Any], unique_id: str) -> None:
    state["base_training_rows"] = [
        row for row in state.get("base_training_rows", [])
        if row.get("target_id") != unique_id and row.get("contributor_id") != unique_id
    ]


def refresh_state(state_path: str | Path) -> dict[str, Any]:
    state_path = Path(state_path).resolve(strict=True)
    state = load_json(state_path)
    source_before = snapshot(state["source_asset"]["path"])
    expected = state["source_asset"]
    if (source_before.sha256, source_before.size, source_before.mtime_ns) != (
        expected["sha256"], int(expected["size"]), int(expected["mtime_ns"])
    ):
        raise SafetyError("source hash, size, or modification time no longer matches workspace metadata")
    output = OutputRoot(state_path.parent.parent, [source_before.path])
    output.assert_contains(state_path)
    items = {item["id"]: item for item in state["items"]}
    examples = state.setdefault("examples", {})
    for unique_id, example in examples.items():
        if "correction_diagnostics" not in example:
            example["correction_diagnostics"] = _correction_diagnostics(
                output, items[unique_id], example, examples
            )
    _ensure_document_history(state)
    if state.get("base_training_schema_version") != BASE_TRAINING_SCHEMA_VERSION:
        _rebuild_base_training_rows(output, state)
    _refresh_recommendations(state)
    _persist_state(output, state)
    _write_productivity_report(output, state)
    assert_unchanged(source_before)
    return state


def write_ui_state(state_path: str | Path) -> dict[str, Any]:
    state_path = Path(state_path).resolve(strict=True)
    state = load_json(state_path)
    source_before = snapshot(state["source_asset"]["path"])
    expected = state["source_asset"]
    if (source_before.sha256, source_before.size, source_before.mtime_ns) != (
        expected["sha256"], int(expected["size"]), int(expected["mtime_ns"])
    ):
        raise SafetyError("source hash, size, or modification time no longer matches workspace metadata")
    output = OutputRoot(state_path.parent.parent, [source_before.path])
    output.assert_contains(state_path)
    output.atomic_write_json_compact("metadata/ui_state.json", _ui_state(state))
    assert_unchanged(source_before)
    return state


def _write_work_reports(
    output: OutputRoot,
    items: dict[str, dict[str, Any]],
    examples: dict[str, dict[str, Any]],
) -> None:
    report_rows = []
    for item_id, example in sorted(examples.items(), key=lambda value: items[value[0]]["first_frame"]):
        report_item = items[item_id]
        report_rows.append({
            "unique_id": item_id,
            "representative_frame": report_item["first_frame"],
            "occurrence_frames": [int(value["frame"]) for value in report_item["occurrences"]],
            "occurrence_count": report_item["frequency"],
            "tier": example["tier"],
            "generation_method": example["generation_method"],
            "recorded_at": example.get("recorded_at", ""),
            "target_png": example["target_png"],
        })
    output.atomic_write_json("metadata/manual_work_report.json", {"examples": report_rows})
    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=(
        "unique_id", "representative_frame", "occurrence_frames", "occurrence_count",
        "tier", "generation_method", "recorded_at", "target_png",
    ))
    writer.writeheader()
    for row in report_rows:
        writer.writerow({**row, "occurrence_frames": ",".join(map(str, row["occurrence_frames"]))})
    output.atomic_write_bytes("metadata/manual_work_report.csv", csv_buffer.getvalue().encode("utf-8"))


def _write_productivity_report(output: OutputRoot, state: dict[str, Any]) -> None:
    report = {
        "semantic_layer": state.get("semantic_layer"),
        "completion": state.get("completion", {}),
        "prediction_outcomes": state.get("prediction_outcomes", {}),
        "base_training_summary": state.get("base_training_summary", {}),
        "predictions_ready": state.get("predictions_ready", 0),
        "consensus_predictions_ready": state.get("consensus_predictions_ready", 0),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    output.atomic_write_json("metadata/productivity_report.json", report)
    buffer = io.StringIO(newline="")
    fields = (
        "band", "recorded", "accepted", "corrected", "rejected", "reviewed",
        "acceptance_rate", "median_changed_pixels_position_independent", "median_changed_global_pixels",
    )
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for band, values in report.get("prediction_outcomes", {}).get("bands", {}).items():
        writer.writerow({"band": band, **{field: values.get(field) for field in fields if field != "band"}})
    output.atomic_write_bytes("metadata/productivity_report.csv", buffer.getvalue().encode("utf-8"))


def undo_last_record(
    state_path: str | Path,
    unique_id: str,
    expected_recorded_at: str,
) -> dict[str, Any]:
    state_path = Path(state_path).resolve(strict=True)
    state = load_json(state_path)
    source_before = snapshot(state["source_asset"]["path"])
    expected = state["source_asset"]
    if (source_before.sha256, source_before.size, source_before.mtime_ns) != (
        expected["sha256"], int(expected["size"]), int(expected["mtime_ns"])
    ):
        raise SafetyError("source hash, size, or modification time no longer matches workspace metadata")
    output = OutputRoot(state_path.parent.parent, [source_before.path])
    output.assert_contains(state_path)
    activity = state.get("activity_log", [])
    if not activity:
        raise ValueError("there is no recorded result to undo")
    last = activity[-1]
    if last.get("unique_id") != unique_id or last.get("recorded_at") != expected_recorded_at:
        raise ValueError("the requested record is no longer the most recent activity")
    examples = state.setdefault("examples", {})
    if unique_id not in examples:
        raise ValueError("the most recent activity has no matching example")
    _ensure_document_history(state)
    example = examples.pop(unique_id)
    activity.pop()
    state["redo_stack"].append({
        "unique_id": unique_id,
        "recorded_at": last["recorded_at"],
        "example": example,
        "activity": last,
        "undone_at": datetime.now(timezone.utc).isoformat(),
    })
    state["document_revision"] += 1
    _remove_base_training_rows(state, unique_id)
    _refresh_recommendations(state)
    state["recommend_next"] = state.get("base_recommendations", {}).get(unique_id) or {
        "id": unique_id,
        "mode": "manual",
        "reason": "Reopened the last recorded result for review after targeted undo.",
    }
    state["recommendation_queue"] = [unique_id]
    _persist_state(output, state)
    _write_work_reports(output, {item["id"]: item for item in state["items"]}, examples)
    _write_productivity_report(output, state)
    output.atomic_write_json(
        "metadata/diagnostics.json",
        {
            "recommend_next": state["recommend_next"],
            "coverage": state["coverage"],
            "completion": state["completion"],
            "nearest_trusted_examples": state["retrieval"],
        },
    )
    assert_unchanged(source_before)
    return state


def redo_last_record(
    state_path: str | Path,
    unique_id: str,
    expected_recorded_at: str,
) -> dict[str, Any]:
    state_path = Path(state_path).resolve(strict=True)
    state = load_json(state_path)
    source_before = snapshot(state["source_asset"]["path"])
    expected = state["source_asset"]
    if (source_before.sha256, source_before.size, source_before.mtime_ns) != (
        expected["sha256"], int(expected["size"]), int(expected["mtime_ns"])
    ):
        raise SafetyError("source hash, size, or modification time no longer matches workspace metadata")
    output = OutputRoot(state_path.parent.parent, [source_before.path])
    output.assert_contains(state_path)
    _ensure_document_history(state)
    stack = state["redo_stack"]
    if not stack:
        raise ValueError("there is no assistant record to redo")
    entry = stack[-1]
    if entry.get("unique_id") != unique_id or entry.get("recorded_at") != expected_recorded_at:
        raise ValueError("the requested record is no longer the most recent redo entry")
    examples = state.setdefault("examples", {})
    if unique_id in examples:
        raise ValueError("cannot redo a result that is already recorded")
    example = entry["example"]
    target = output.assert_contains(example["target_png"])
    if pixel_hash(read_png(target)) != example["target_hash"]:
        raise ValueError("redo target PNG no longer matches its recorded hash")
    examples[unique_id] = example
    state.setdefault("activity_log", []).append(entry["activity"])
    stack.pop()
    state["document_revision"] += 1
    _append_base_training_rows(output, state, unique_id)
    _refresh_recommendations(state)
    items = {item["id"]: item for item in state["items"]}
    _persist_state(output, state)
    _write_work_reports(output, items, examples)
    _write_productivity_report(output, state)
    output.atomic_write_json(
        "metadata/diagnostics.json",
        {
            "recommend_next": state["recommend_next"],
            "coverage": state["coverage"],
            "completion": state["completion"],
            "nearest_trusted_examples": state["retrieval"],
        },
    )
    assert_unchanged(source_before)
    return state


def reject_prediction(
    state_path: str | Path,
    unique_id: str,
    trusted_examples_used: list[str],
    source_distance: float,
    confidence_band: str,
) -> dict[str, Any]:
    if confidence_band not in {"high", "review", "weak", "consensus", "temporal", "spline"}:
        raise ValueError("unknown prediction confidence band")
    state_path = Path(state_path).resolve(strict=True)
    state = load_json(state_path)
    source_before = snapshot(state["source_asset"]["path"])
    expected = state["source_asset"]
    if (source_before.sha256, source_before.size, source_before.mtime_ns) != (
        expected["sha256"], int(expected["size"]), int(expected["mtime_ns"])
    ):
        raise SafetyError("source hash, size, or modification time no longer matches workspace metadata")
    output = OutputRoot(state_path.parent.parent, [source_before.path])
    output.assert_contains(state_path)
    known = {item["id"]: item for item in state["items"]}
    if unique_id not in known:
        raise ValueError(f"unknown unique cel: {unique_id}")
    if unique_id in state.get("examples", {}):
        raise ValueError("cannot reject a prediction after a result was recorded")
    trusted = state.get("examples", {})
    if not trusted_examples_used or any(value not in trusted for value in trusted_examples_used):
        raise ValueError("rejection provenance does not match trusted examples")
    _ensure_document_history(state)
    state["redo_stack"] = []
    state.setdefault("rejection_log", []).append({
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "unique_id": unique_id,
        "representative_frame": known[unique_id]["first_frame"],
        "occurrence_frames": [int(value["frame"]) for value in known[unique_id]["occurrences"]],
        "trusted_examples_used": list(trusted_examples_used),
        "source_distance": round(float(source_distance), 6),
        "confidence_band": confidence_band,
        "outcome": "rejected-started-clean",
    })
    _refresh_recommendations(state)
    _persist_state(output, state)
    _write_productivity_report(output, state)
    output.atomic_write_json(
        "metadata/diagnostics.json",
        {
            "recommend_next": state["recommend_next"],
            "coverage": state["coverage"],
            "completion": state["completion"],
            "prediction_outcomes": state["prediction_outcomes"],
            "nearest_trusted_examples": state["retrieval"],
        },
    )
    assert_unchanged(source_before)
    return state


def record_example(
    state_path: str | Path,
    unique_id: str,
    target_png: str | Path,
    tier: str,
    generation_method: str,
    target_position: dict[str, int] | None = None,
    trusted_examples_used: list[str] | None = None,
    prediction_source_distance: float | None = None,
    prediction_confidence_band: str | None = None,
    prediction_target_png: str | Path | None = None,
    prediction_target_position: dict[str, int] | None = None,
) -> dict[str, Any]:
    if tier not in TRUST_WEIGHTS:
        raise ValueError("tier must be A, B, C, or D")
    state_path = Path(state_path).resolve(strict=True)
    state = load_json(state_path)
    source_before = snapshot(state["source_asset"]["path"])
    expected = state["source_asset"]
    if (source_before.sha256, source_before.size, source_before.mtime_ns) != (
        expected["sha256"], int(expected["size"]), int(expected["mtime_ns"])
    ):
        raise SafetyError("source hash, size, or modification time no longer matches workspace metadata")
    root_path = state_path.parent.parent
    output = OutputRoot(root_path, [source_before.path])
    output.assert_contains(state_path)
    target = output.assert_contains(target_png)
    target_image = read_png(target)
    known = {item["id"]: item for item in state["items"]}
    if unique_id not in known:
        raise ValueError(f"unknown unique cel: {unique_id}")
    recorded_at = datetime.now(timezone.utc).isoformat()
    _ensure_document_history(state)
    examples = state.setdefault("examples", {})
    existing = examples.get(unique_id)
    if existing and existing.get("tier") != "D":
        raise ValueError("unique cel already has a recorded result; undo it before recording again")
    if existing:
        state["activity_log"] = [
            value for value in state.get("activity_log", [])
            if not (value.get("unique_id") == unique_id and value.get("tier") == "D")
        ]
        _remove_base_training_rows(state, unique_id)
    example_value = {
        "tier": tier,
        "trusted_weight": TRUST_WEIGHTS[tier],
        "target_png": str(target),
        "target_hash": pixel_hash(target_image),
        "target_position": target_position or known[unique_id]["bbox"],
        "generation_method": generation_method,
        "trusted_examples_used": trusted_examples_used or [],
        "recorded_at": recorded_at,
    }
    if prediction_source_distance is not None:
        example_value["prediction_source_distance"] = round(float(prediction_source_distance), 6)
    if prediction_confidence_band is not None:
        example_value["prediction_confidence_band"] = prediction_confidence_band
    if prediction_target_png is not None:
        prediction_target = output.assert_contains(prediction_target_png)
        read_png(prediction_target)
        example_value["prediction_target_png"] = str(prediction_target)
        if prediction_target_position is None:
            raise ValueError("prediction target position is required with a prediction target PNG")
        example_value["prediction_target_position"] = {
            "x": int(prediction_target_position["x"]),
            "y": int(prediction_target_position["y"]),
        }
    example_value["correction_diagnostics"] = _correction_diagnostics(
        output, known[unique_id], example_value, examples
    )
    examples[unique_id] = example_value
    item = known[unique_id]
    state.setdefault("activity_log", []).append({
        "recorded_at": recorded_at,
        "unique_id": unique_id,
        "representative_frame": item["first_frame"],
        "occurrence_frames": [int(value["frame"]) for value in item["occurrences"]],
        "tier": tier,
        "generation_method": generation_method,
        "trusted_examples_used": trusted_examples_used or [],
        "prediction_source_distance": prediction_source_distance,
        "prediction_confidence_band": prediction_confidence_band,
    })
    state["redo_stack"] = []
    state["document_revision"] += 1
    _append_base_training_rows(output, state, unique_id)
    _refresh_recommendations(state)
    _persist_state(output, state)
    _write_work_reports(output, known, examples)
    _write_productivity_report(output, state)
    output.atomic_write_json(
        "metadata/diagnostics.json",
        {
            "recommend_next": state["recommend_next"],
            "coverage": state["coverage"],
            "nearest_trusted_examples": state["retrieval"],
        },
    )
    assert_unchanged(source_before)
    return state
