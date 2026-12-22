from __future__ import annotations

import hashlib
import statistics
from pathlib import Path
from typing import Any

from ..contours import (
    fit_contour_deformation,
    fit_contour_interpolation,
    pixel_map_image,
    warp_pixels,
)
from ..png import encode_png, read_png
from ..safeio import OutputRoot


def _occurrence_target_position(
    item: dict[str, Any],
    occurrence: dict[str, Any],
    example: dict[str, Any],
) -> dict[str, int]:
    representative = item["occurrences"][0]["position"]
    position = occurrence["position"]
    target = example["target_position"]
    return {
        "x": int(target["x"]) + int(position["x"]) - int(representative["x"]),
        "y": int(target["y"]) + int(position["y"]) - int(representative["y"]),
    }


def render_spline_candidate(
    state: dict[str, Any],
    target_index: int,
    output: OutputRoot,
    trust_weights: dict[str, float],
    regularization: float = 0.01,
) -> dict[str, Any] | None:
    items = state["items"]
    ids = [item["id"] for item in items]
    examples = state.get("examples", {})
    current = items[target_index]
    current_occurrence = current["occurrences"][0]
    current_tag = current_occurrence.get("tag")
    if not current_tag:
        return None
    current_frame = int(current_occurrence["frame"])
    rejected = {
        example_id
        for value in state.get("rejection_log", [])
        if value.get("unique_id") == ids[target_index]
        for example_id in value.get("trusted_examples_used", [])
    }
    finished: list[dict[str, Any]] = []
    for candidate_index, item in enumerate(items):
        candidate_id = ids[candidate_index]
        example = examples.get(candidate_id)
        if (
            not example
            or trust_weights.get(example.get("tier"), 0.0) <= 0
            or candidate_id in rejected
        ):
            continue
        for occurrence in item["occurrences"]:
            if occurrence.get("tag") != current_tag:
                continue
            frame = int(occurrence["frame"])
            if frame == current_frame:
                continue
            finished.append({
                "id": candidate_id,
                "index": candidate_index,
                "item": item,
                "example": example,
                "occurrence": occurrence,
                "frame": frame,
                "target_position": _occurrence_target_position(item, occurrence, example),
            })
    if not finished:
        return None

    previous = [value for value in finished if value["frame"] < current_frame]
    following = [value for value in finished if value["frame"] > current_frame]
    left = max(previous, key=lambda value: (value["frame"], value["id"])) if previous else None
    right = min(following, key=lambda value: (value["frame"], value["id"])) if following else None

    supporting: list[dict[str, Any]]
    diagnostics: dict[str, Any]
    if left and right:
        amount = (current_frame - left["frame"]) / (right["frame"] - left["frame"])
        left_target = read_png(output.assert_contains(left["example"]["target_png"]))
        right_target = read_png(output.assert_contains(right["example"]["target_png"]))
        deformation = fit_contour_interpolation(
            left_target,
            right_target,
            amount,
            (left["target_position"]["x"], left["target_position"]["y"]),
            (right["target_position"]["x"], right["target_position"]["y"]),
            regularization=regularization,
        )
        warped = warp_pixels(left_target, left["target_position"], deformation)
        supporting = [left, right]
        method = "contour-spline-between-finished-v1"
        reason = (
            f"Offline spline interpolation between finished frames {left['frame']} and "
            f"{right['frame']} in tag {current_tag} ({amount:.0%} through the interval)."
        )
        diagnostics = {
            **deformation.diagnostics,
            "kind": "between-finished-targets",
            "left_frame": left["frame"],
            "right_frame": right["frame"],
            "requested_frame": current_frame,
        }
        reference_images = [left_target, right_target]
    else:
        contributor = min(
            finished,
            key=lambda value: (abs(value["frame"] - current_frame), value["frame"], value["id"]),
        )
        contributor_source = read_png(output.assert_contains(contributor["item"]["source_png"]))
        current_source = read_png(output.assert_contains(current["source_png"]))
        contributor_target = read_png(output.assert_contains(contributor["example"]["target_png"]))
        contributor_source_position = contributor["occurrence"]["position"]
        current_source_position = current_occurrence["position"]
        deformation = fit_contour_deformation(
            contributor_source,
            current_source,
            (int(contributor_source_position["x"]), int(contributor_source_position["y"])),
            (int(current_source_position["x"]), int(current_source_position["y"])),
            regularization=regularization,
        )
        warped = warp_pixels(contributor_target, contributor["target_position"], deformation)
        supporting = [contributor]
        method = "contour-spline-source-guided-v1"
        reason = (
            f"Offline source-guided spline deformation from finished frame "
            f"{contributor['frame']} in tag {current_tag}."
        )
        diagnostics = {
            **deformation.diagnostics,
            "kind": "source-guided-one-sided",
            "contributor_frame": contributor["frame"],
            "requested_frame": current_frame,
        }
        reference_images = [contributor_source, current_source, contributor_target]

    prediction_image, prediction_position = pixel_map_image(warped)
    reference_extent = max(
        value for image in reference_images for value in (image.width, image.height)
    )
    if (
        prediction_image.width > max(64, reference_extent * 6 + 32)
        or prediction_image.height > max(64, reference_extent * 6 + 32)
        or prediction_image.width * prediction_image.height > 1_000_000
    ):
        raise ValueError("contour deformation produced an implausibly large prediction")

    supporting_ids = list(dict.fromkeys(value["id"] for value in supporting))
    identity = "|".join((
        ids[target_index],
        method,
        str(state.get("document_revision", 0)),
        *(f"{value['id']}@{value['frame']}" for value in supporting),
    ))
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    prediction_path = output.atomic_write_bytes(
        Path("cache") / "spline-experiment" / f"{ids[target_index]}-{digest}.png",
        encode_png(prediction_image),
    )
    matrix = state["distance_matrix"]
    source_distance = statistics.mean(
        float(matrix[target_index][value["index"]]) for value in supporting
    )
    spline_history = state.get("prediction_outcomes", {}).get("bands", {}).get("spline", {})
    historical = spline_history.get("median_changed_pixels_position_independent")
    return {
        "method": method,
        "example_id": supporting_ids[0],
        "supporting_example_ids": supporting_ids,
        "source_distance": round(source_distance, 6),
        "confidence_band": "spline",
        "confidence_basis": "offline-tag-local-contour-deformation",
        "estimated_correction_pixels": float(historical if historical is not None else 100.0),
        "evidence_count": int(spline_history.get("recorded", 0)),
        "exact_target_consensus": False,
        "target_png": str(prediction_path),
        "target_position": prediction_position,
        "position_policy": "absolute-generated-position",
        "reason": reason,
        "spline_diagnostics": diagnostics,
    }
