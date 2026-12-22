from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import statistics
from pathlib import Path
from typing import Any, Iterable

from .png import RGBAImage, read_png
from .safeio import load_json


Point = tuple[float, float]
PixelMap = dict[tuple[int, int], bytes]


@dataclass(frozen=True)
class ContourSignature:
    outer: tuple[Point, ...]
    regions: tuple[tuple[bytes, tuple[Point, ...]], ...]
    width: int
    height: int
    opaque_pixels: int


def _opaque_mask(image: RGBAImage, color: bytes | None = None) -> set[tuple[int, int]]:
    result: set[tuple[int, int]] = set()
    for y in range(image.height):
        for x in range(image.width):
            offset = (y * image.width + x) * 4
            value = image.pixels[offset : offset + 4]
            if value[3] > 0 and (color is None or value == color):
                result.add((x, y))
    return result


def _edge_direction(edge: tuple[tuple[int, int], tuple[int, int]]) -> int:
    (x1, y1), (x2, y2) = edge
    return {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}[(x2 - x1, y2 - y1)]


def _boundary_loops(mask: set[tuple[int, int]]) -> list[list[Point]]:
    edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for x, y in mask:
        if (x, y - 1) not in mask:
            edges.add(((x, y), (x + 1, y)))
        if (x + 1, y) not in mask:
            edges.add(((x + 1, y), (x + 1, y + 1)))
        if (x, y + 1) not in mask:
            edges.add(((x + 1, y + 1), (x, y + 1)))
        if (x - 1, y) not in mask:
            edges.add(((x, y + 1), (x, y)))
    outgoing: dict[tuple[int, int], list[tuple[tuple[int, int], tuple[int, int]]]] = defaultdict(list)
    for edge in edges:
        outgoing[edge[0]].append(edge)
    unused = set(edges)
    loops: list[list[Point]] = []
    while unused:
        first = min(unused)
        edge = first
        vertices: list[Point] = []
        while edge in unused:
            unused.remove(edge)
            vertices.append((float(edge[0][0]), float(edge[0][1])))
            end = edge[1]
            if end == first[0]:
                break
            candidates = [candidate for candidate in outgoing.get(end, []) if candidate in unused]
            if not candidates:
                vertices = []
                break
            previous = _edge_direction(edge)
            priority = {1: 0, 0: 1, 3: 2, 2: 3}
            edge = min(candidates, key=lambda candidate: (
                priority[(_edge_direction(candidate) - previous) % 4], candidate
            ))
        if len(vertices) >= 4:
            loops.append(vertices)
    return loops


def _area(loop: list[Point]) -> float:
    return 0.5 * sum(
        loop[index][0] * loop[(index + 1) % len(loop)][1]
        - loop[(index + 1) % len(loop)][0] * loop[index][1]
        for index in range(len(loop))
    )


def largest_contour(
    image: RGBAImage,
    offset: tuple[int, int] = (0, 0),
    color: bytes | None = None,
) -> list[Point]:
    loops = _boundary_loops(_opaque_mask(image, color))
    if not loops:
        return []
    loop = max(loops, key=lambda value: abs(_area(value)))
    return [(x + offset[0], y + offset[1]) for x, y in loop]


def _resample_closed(loop: list[Point], count: int) -> list[Point]:
    if not loop or count < 1:
        return []
    segments: list[tuple[Point, Point, float]] = []
    perimeter = 0.0
    for index, start in enumerate(loop):
        end = loop[(index + 1) % len(loop)]
        length = math.hypot(end[0] - start[0], end[1] - start[1])
        if length:
            segments.append((start, end, length))
            perimeter += length
    if not segments or perimeter == 0:
        return [loop[0]] * count
    result: list[Point] = []
    segment_index = 0
    segment_start = 0.0
    for sample in range(count):
        distance = sample * perimeter / count
        while segment_index + 1 < len(segments) and distance >= segment_start + segments[segment_index][2]:
            segment_start += segments[segment_index][2]
            segment_index += 1
        start, end, length = segments[segment_index]
        amount = (distance - segment_start) / length
        result.append((start[0] + (end[0] - start[0]) * amount, start[1] + (end[1] - start[1]) * amount))
    return result


def _centroid(points: list[Point]) -> Point:
    return (
        sum(point[0] for point in points) / len(points),
        sum(point[1] for point in points) / len(points),
    )


def _correspond_closed(left: list[Point], right: list[Point]) -> tuple[list[Point], float]:
    if len(left) != len(right) or not left:
        raise ValueError("closed contour samples must be non-empty and equally sized")
    count = len(left)
    lc = _centroid(left)
    rc = _centroid(right)
    left_centered = [(x - lc[0], y - lc[1]) for x, y in left]
    right_centered = [(x - rc[0], y - rc[1]) for x, y in right]
    left_scale = max(1.0, math.sqrt(sum(x * x + y * y for x, y in left_centered) / count))
    right_scale = max(1.0, math.sqrt(sum(x * x + y * y for x, y in right_centered) / count))
    left_normal = [(x / left_scale, y / left_scale) for x, y in left_centered]
    right_normal = [(x / right_scale, y / right_scale) for x, y in right_centered]
    best: tuple[float, list[Point]] | None = None
    for direction in (1, -1):
        for shift in range(count):
            candidate = [right[(shift + direction * index) % count] for index in range(count)]
            candidate_normal = [right_normal[(shift + direction * index) % count] for index in range(count)]
            position_cost = sum(
                (left_normal[index][0] - candidate_normal[index][0]) ** 2
                + (left_normal[index][1] - candidate_normal[index][1]) ** 2
                for index in range(count)
            ) / count
            tangent_cost = 0.0
            for index in range(count):
                left_next = left_normal[(index + 1) % count]
                right_next = candidate_normal[(index + 1) % count]
                ldx = left_next[0] - left_normal[index][0]
                ldy = left_next[1] - left_normal[index][1]
                rdx = right_next[0] - candidate_normal[index][0]
                rdy = right_next[1] - candidate_normal[index][1]
                tangent_cost += (ldx - rdx) ** 2 + (ldy - rdy) ** 2
            cost = position_cost + 0.2 * tangent_cost / count
            if best is None or cost < best[0]:
                best = (cost, candidate)
    assert best is not None
    return best[1], best[0]


def _common_region_colors(left: RGBAImage, right: RGBAImage, limit: int = 2) -> list[bytes]:
    def counts(image: RGBAImage) -> Counter[bytes]:
        return Counter(
            image.pixels[offset : offset + 4]
            for offset in range(0, len(image.pixels), 4)
            if image.pixels[offset + 3] > 0
        )
    lc, rc = counts(left), counts(right)
    common = [color for color in lc.keys() & rc.keys() if min(lc[color], rc[color]) >= 4]
    common.sort(key=lambda color: (-min(lc[color], rc[color]), color))
    return common[:limit]


def contour_signature(
    image: RGBAImage,
    silhouette_samples: int = 24,
    region_samples: int = 8,
    region_limit: int = 4,
) -> ContourSignature:
    outer = _resample_closed(largest_contour(image), silhouette_samples)
    if len(outer) < 3:
        raise ValueError("image does not have a usable opaque contour")
    colors = Counter(
        image.pixels[offset : offset + 4]
        for offset in range(0, len(image.pixels), 4)
        if image.pixels[offset + 3] > 0
    )
    regions = []
    for color, count in sorted(colors.items(), key=lambda value: (-value[1], value[0])):
        if count < 4:
            continue
        loop = largest_contour(image, color=color)
        if len(loop) >= 4:
            regions.append((color, tuple(_resample_closed(loop, region_samples))))
        if len(regions) >= region_limit:
            break
    return ContourSignature(
        tuple(outer), tuple(regions), image.width, image.height, sum(colors.values())
    )


def contour_signature_distance(
    left: ContourSignature,
    right: ContourSignature,
) -> tuple[float, dict[str, Any]]:
    _, outer_cost = _correspond_closed(list(left.outer), list(right.outer))
    left_regions = dict(left.regions)
    right_regions = dict(right.regions)
    region_costs = []
    for color in left_regions.keys() & right_regions.keys():
        _, cost = _correspond_closed(list(left_regions[color]), list(right_regions[color]))
        region_costs.append(min(1.0, cost))
    region_cost = statistics.median(region_costs) if region_costs else 0.25
    raw_size_cost = min(1.0,
        abs(left.width - right.width) / max(left.width, right.width)
        + abs(left.height - right.height) / max(left.height, right.height)
    )
    raw_mass_cost = abs(left.opaque_pixels - right.opaque_pixels) / max(left.opaque_pixels, right.opaque_pixels)
    size_cost = max(0.0, (raw_size_cost - 0.05) / 0.95)
    mass_cost = max(0.0, (raw_mass_cost - 0.05) / 0.95)
    total = 0.65 * math.sqrt(max(0.0, outer_cost)) + 0.15 * region_cost + 0.10 * size_cost + 0.10 * mass_cost
    return min(1.0, total), {
        "outer_contour_cost": round(math.sqrt(max(0.0, outer_cost)), 6),
        "region_contour_cost": round(region_cost, 6),
        "matched_color_regions": len(region_costs),
        "size_cost": round(size_cost, 6),
        "opaque_mass_cost": round(mass_cost, 6),
    }


def contour_landmarks(
    left: RGBAImage,
    right: RGBAImage,
    left_offset: tuple[int, int] = (0, 0),
    right_offset: tuple[int, int] = (0, 0),
    silhouette_samples: int = 24,
    region_samples: int = 8,
) -> tuple[list[Point], list[Point], dict[str, Any]]:
    left_outer = _resample_closed(largest_contour(left, left_offset), silhouette_samples)
    right_outer_raw = _resample_closed(largest_contour(right, right_offset), silhouette_samples)
    if len(left_outer) < 3 or len(right_outer_raw) < 3:
        raise ValueError("source image does not have a usable opaque contour")
    right_outer, outer_cost = _correspond_closed(left_outer, right_outer_raw)
    source = list(left_outer)
    target = list(right_outer)
    region_details = []
    for color in _common_region_colors(left, right):
        left_loop = largest_contour(left, left_offset, color)
        right_loop = largest_contour(right, right_offset, color)
        if len(left_loop) < 4 or len(right_loop) < 4:
            continue
        left_region = _resample_closed(left_loop, region_samples)
        right_region_raw = _resample_closed(right_loop, region_samples)
        right_region, cost = _correspond_closed(left_region, right_region_raw)
        if cost > 0.08:
            region_details.append({
                "rgba": list(color), "correspondence_cost": round(cost, 6), "used": False,
            })
            continue
        source.extend(left_region)
        target.extend(right_region)
        region_details.append({
            "rgba": list(color), "correspondence_cost": round(cost, 6), "used": True,
        })
    return source, target, {
        "silhouette_correspondence_cost": round(outer_cost, 6),
        "landmark_count": len(source),
        "color_regions": region_details,
    }


def _radial_basis(distance_squared: float) -> float:
    return 0.0 if distance_squared <= 1e-12 else distance_squared * math.log(distance_squared)


def _solve(matrix: list[list[float]], values: list[float]) -> list[float]:
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        try:
            solved = np.linalg.solve(np.asarray(matrix, dtype=np.float64), np.asarray(values, dtype=np.float64))
        except np.linalg.LinAlgError as error:
            raise ValueError("contour landmarks produced a singular deformation") from error
        return [float(value) for value in solved]
    size = len(values)
    augmented = [list(matrix[row]) + [values[row]] for row in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-10:
            raise ValueError("contour landmarks produced a singular deformation")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        scale = augmented[column][column]
        augmented[column] = [value / scale for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    augmented[row][index] - factor * augmented[column][index]
                    for index in range(size + 1)
                ]
    return [augmented[row][-1] for row in range(size)]


@dataclass(frozen=True)
class ThinPlateSpline:
    control_points: tuple[Point, ...]
    weights_x: tuple[float, ...]
    weights_y: tuple[float, ...]
    affine_x: tuple[float, float, float]
    affine_y: tuple[float, float, float]
    origin: Point
    scale: float

    @classmethod
    def fit(
        cls,
        source: list[Point],
        target: list[Point],
        regularization: float = 0.01,
    ) -> "ThinPlateSpline":
        if len(source) != len(target) or len(source) < 3:
            raise ValueError("thin-plate spline needs at least three paired landmarks")
        origin = _centroid(source)
        scale = max(
            1.0,
            max(math.hypot(point[0] - origin[0], point[1] - origin[1]) for point in source),
        )
        normalized = [((x - origin[0]) / scale, (y - origin[1]) / scale) for x, y in source]
        count = len(source)
        size = count + 3
        matrix = [[0.0] * size for _ in range(size)]
        for row, point in enumerate(normalized):
            for column, other in enumerate(normalized):
                distance_squared = (point[0] - other[0]) ** 2 + (point[1] - other[1]) ** 2
                matrix[row][column] = _radial_basis(distance_squared)
            matrix[row][row] += regularization
            matrix[row][count : count + 3] = [1.0, point[0], point[1]]
            matrix[count][row] = 1.0
            matrix[count + 1][row] = point[0]
            matrix[count + 2][row] = point[1]
        target_x = [point[0] for point in target] + [0.0, 0.0, 0.0]
        target_y = [point[1] for point in target] + [0.0, 0.0, 0.0]
        solved_x = _solve(matrix, target_x)
        solved_y = _solve(matrix, target_y)
        return cls(
            tuple(normalized), tuple(solved_x[:count]), tuple(solved_y[:count]),
            tuple(solved_x[count:]), tuple(solved_y[count:]), origin, scale,
        )

    def map(self, point: Point) -> Point:
        x = (point[0] - self.origin[0]) / self.scale
        y = (point[1] - self.origin[1]) / self.scale
        out_x = self.affine_x[0] + self.affine_x[1] * x + self.affine_x[2] * y
        out_y = self.affine_y[0] + self.affine_y[1] * x + self.affine_y[2] * y
        for index, control in enumerate(self.control_points):
            basis = _radial_basis((x - control[0]) ** 2 + (y - control[1]) ** 2)
            out_x += self.weights_x[index] * basis
            out_y += self.weights_y[index] * basis
        return out_x, out_y


@dataclass(frozen=True)
class ContourDeformation:
    forward: ThinPlateSpline
    inverse: ThinPlateSpline
    diagnostics: dict[str, Any]


def fit_contour_deformation(
    left: RGBAImage,
    right: RGBAImage,
    left_offset: tuple[int, int] = (0, 0),
    right_offset: tuple[int, int] = (0, 0),
    regularization: float = 0.01,
) -> ContourDeformation:
    source, target, diagnostics = contour_landmarks(left, right, left_offset, right_offset)
    forward = ThinPlateSpline.fit(source, target, regularization)
    inverse = ThinPlateSpline.fit(target, source, regularization)
    residuals = [
        math.hypot(mapped[0] - expected[0], mapped[1] - expected[1])
        for mapped, expected in ((forward.map(point), target[index]) for index, point in enumerate(source))
    ]
    diagnostics = {
        **diagnostics,
        "landmark_fit_median_error": round(statistics.median(residuals), 6),
        "landmark_fit_max_error": round(max(residuals), 6),
    }
    return ContourDeformation(forward, inverse, diagnostics)


def fit_contour_interpolation(
    left: RGBAImage,
    right: RGBAImage,
    amount: float,
    left_offset: tuple[int, int] = (0, 0),
    right_offset: tuple[int, int] = (0, 0),
    regularization: float = 0.01,
) -> ContourDeformation:
    if not 0.0 < amount < 1.0:
        raise ValueError("contour interpolation amount must be strictly between zero and one")
    source, target, diagnostics = contour_landmarks(
        left, right, left_offset, right_offset
    )
    interpolated = [
        (
            start[0] + (end[0] - start[0]) * amount,
            start[1] + (end[1] - start[1]) * amount,
        )
        for start, end in zip(source, target)
    ]
    forward = ThinPlateSpline.fit(source, interpolated, regularization)
    inverse = ThinPlateSpline.fit(interpolated, source, regularization)
    residuals = [
        math.hypot(mapped[0] - expected[0], mapped[1] - expected[1])
        for mapped, expected in (
            (forward.map(point), interpolated[index])
            for index, point in enumerate(source)
        )
    ]
    diagnostics = {
        **diagnostics,
        "interpolation_amount": round(amount, 6),
        "landmark_fit_median_error": round(statistics.median(residuals), 6),
        "landmark_fit_max_error": round(max(residuals), 6),
    }
    return ContourDeformation(forward, inverse, diagnostics)


def opaque_global_pixels(image: RGBAImage, position: dict[str, int] | tuple[int, int]) -> PixelMap:
    if isinstance(position, dict):
        origin = int(position["x"]), int(position["y"])
    else:
        origin = position
    result: PixelMap = {}
    for y in range(image.height):
        for x in range(image.width):
            offset = (y * image.width + x) * 4
            color = image.pixels[offset : offset + 4]
            if color[3] > 0:
                result[(origin[0] + x, origin[1] + y)] = color
    return result


def warp_pixels(
    image: RGBAImage,
    position: dict[str, int] | tuple[int, int],
    deformation: ContourDeformation,
) -> PixelMap:
    source = opaque_global_pixels(image, position)
    if not source:
        return {}
    mapped = [deformation.forward.map((float(x), float(y))) for x, y in source]
    min_x = math.floor(min(point[0] for point in mapped)) - 1
    max_x = math.ceil(max(point[0] for point in mapped)) + 1
    min_y = math.floor(min(point[1] for point in mapped)) - 1
    max_y = math.ceil(max(point[1] for point in mapped)) + 1
    result: PixelMap = {}
    for y in range(min_y, max_y + 1):
        for x in range(min_x, max_x + 1):
            source_point = deformation.inverse.map((float(x), float(y)))
            sample = math.floor(source_point[0] + 0.5), math.floor(source_point[1] + 0.5)
            color = source.get(sample)
            if color is not None:
                result[(x, y)] = color
    return result


def pixel_map_image(pixels: PixelMap) -> tuple[RGBAImage, dict[str, int]]:
    if not pixels:
        raise ValueError("cannot create a prediction image from an empty pixel map")
    min_x = min(point[0] for point in pixels)
    max_x = max(point[0] for point in pixels)
    min_y = min(point[1] for point in pixels)
    max_y = max(point[1] for point in pixels)
    width, height = max_x - min_x + 1, max_y - min_y + 1
    data = bytearray(width * height * 4)
    for (x, y), color in pixels.items():
        offset = ((y - min_y) * width + (x - min_x)) * 4
        data[offset : offset + 4] = color
    return RGBAImage(width, height, bytes(data)), {"x": min_x, "y": min_y}


def pixel_difference(predicted: PixelMap, final: PixelMap) -> dict[str, int]:
    coordinates = predicted.keys() | final.keys()
    added = sum(point not in predicted for point in coordinates if point in final)
    removed = sum(point not in final for point in coordinates if point in predicted)
    recolored = sum(
        point in predicted and point in final and predicted[point] != final[point]
        for point in coordinates
    )
    return {"added": added, "removed": removed, "recolored": recolored, "total_changed": added + removed + recolored}


def best_translation_difference(
    predicted: PixelMap,
    final: PixelMap,
    search_radius: int = 4,
) -> dict[str, Any]:
    if not predicted or not final:
        difference = pixel_difference(predicted, final)
        return {**difference, "translation": {"x": 0, "y": 0}}
    predicted_center = (
        sum(point[0] for point in predicted) / len(predicted),
        sum(point[1] for point in predicted) / len(predicted),
    )
    final_center = (
        sum(point[0] for point in final) / len(final),
        sum(point[1] for point in final) / len(final),
    )
    center_dx = round(final_center[0] - predicted_center[0])
    center_dy = round(final_center[1] - predicted_center[1])
    best: tuple[int, int, int, dict[str, int]] | None = None
    for dy in range(center_dy - search_radius, center_dy + search_radius + 1):
        for dx in range(center_dx - search_radius, center_dx + search_radius + 1):
            shifted = {(x + dx, y + dy): color for (x, y), color in predicted.items()}
            difference = pixel_difference(shifted, final)
            candidate = (
                difference["total_changed"], abs(dx - center_dx) + abs(dy - center_dy),
                abs(dx) + abs(dy), difference,
            )
            if best is None or candidate[:3] < best[:3]:
                best = candidate
                best_shift = dx, dy
    assert best is not None
    return {**best[3], "translation": {"x": best_shift[0], "y": best_shift[1]}}


def evaluate_transfer(
    state: dict[str, Any],
    current_id: str,
    contributor_id: str,
    regularization: float = 0.01,
) -> dict[str, Any]:
    items = {item["id"]: item for item in state["items"]}
    examples = state["examples"]
    current_item, contributor_item = items[current_id], items[contributor_id]
    current_source = read_png(current_item["source_png"])
    contributor_source = read_png(contributor_item["source_png"])
    deformation = fit_contour_deformation(
        contributor_source,
        current_source,
        (int(contributor_item["bbox"]["x"]), int(contributor_item["bbox"]["y"])),
        (int(current_item["bbox"]["x"]), int(current_item["bbox"]["y"])),
        regularization,
    )
    contributor_target = read_png(examples[contributor_id]["target_png"])
    final_target = read_png(examples[current_id]["target_png"])
    predicted = warp_pixels(contributor_target, examples[contributor_id]["target_position"], deformation)
    final = opaque_global_pixels(final_target, examples[current_id]["target_position"])
    unwarped = opaque_global_pixels(contributor_target, examples[contributor_id]["target_position"])
    aligned_residual = best_translation_difference(predicted, final)
    translation_baseline = best_translation_difference(unwarped, final)
    return {
        "current_id": current_id,
        "contributor_id": contributor_id,
        "deformation": deformation.diagnostics,
        "residual": pixel_difference(predicted, final),
        "translation_aligned_residual": aligned_residual,
        "translation_only_baseline": translation_baseline,
        "changed_pixel_improvement": (
            translation_baseline["total_changed"] - aligned_residual["total_changed"]
        ),
        "predicted_opaque_pixels": len(predicted),
        "final_opaque_pixels": len(final),
    }


def evaluate_state_contours(
    state_path: str | Path,
    activity_start: int = 0,
    regularization: float = 0.01,
) -> dict[str, Any]:
    state_path = Path(state_path).resolve(strict=True)
    state = load_json(state_path)
    examples = state.get("examples", {})
    items = {item["id"]: item for item in state["items"]}
    activity = state.get("activity_log", [])
    selected = activity[max(0, activity_start) :]
    order = {entry["unique_id"]: index for index, entry in enumerate(activity)}
    frame_owner = {
        int(occurrence["frame"]): (unique_id, occurrence.get("tag"))
        for unique_id, item in items.items()
        for occurrence in item["occurrences"]
    }
    prediction_rows = []
    adjacent_rows = []
    failures = []
    for entry in selected:
        unique_id = entry["unique_id"]
        if entry.get("generation_method", "").startswith("prediction"):
            contributors = [value for value in examples[unique_id].get("trusted_examples_used", []) if value in examples]
            if contributors:
                try:
                    row = evaluate_transfer(state, unique_id, contributors[0], regularization)
                    row["generation_method"] = entry["generation_method"]
                    row["confidence_band"] = entry.get("prediction_confidence_band")
                    prediction_rows.append(row)
                except (ValueError, OSError) as error:
                    failures.append({"current_id": unique_id, "kind": "prediction", "error": str(error)})
        if entry.get("generation_method") != "manual":
            continue
        prior = {value for value, index in order.items() if index < order[unique_id] and value in examples}
        neighbors: set[str] = set()
        for occurrence in items[unique_id]["occurrences"]:
            frame = int(occurrence["frame"])
            tag = occurrence.get("tag")
            if not tag:
                continue
            for adjacent_frame in (frame - 1, frame + 1):
                adjacent = frame_owner.get(adjacent_frame)
                if adjacent and adjacent[1] == tag and adjacent[0] in prior:
                    neighbors.add(adjacent[0])
        candidates = []
        for neighbor in sorted(neighbors):
            try:
                result = evaluate_transfer(state, unique_id, neighbor, regularization)
                candidates.append(result)
            except (ValueError, OSError) as error:
                failures.append({"current_id": unique_id, "contributor_id": neighbor, "kind": "adjacent", "error": str(error)})
        if candidates:
            adjacent_rows.append(min(candidates, key=lambda value: (
                value["deformation"]["silhouette_correspondence_cost"], value["contributor_id"]
            )))

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        totals = [row["translation_aligned_residual"]["total_changed"] for row in rows]
        baselines = [row["translation_only_baseline"]["total_changed"] for row in rows]
        return {
            "count": len(rows),
            "median_translation_only_changed_pixels": statistics.median(baselines) if baselines else None,
            "median_contour_warp_changed_pixels": statistics.median(totals) if totals else None,
            "mean_contour_warp_changed_pixels": round(statistics.mean(totals), 3) if totals else None,
            "contour_warp_wins": sum(total < baseline for total, baseline in zip(totals, baselines)),
            "translation_only_wins": sum(baseline < total for total, baseline in zip(totals, baselines)),
            "ties": sum(baseline == total for total, baseline in zip(totals, baselines)),
            "at_most_40_changed_pixels": sum(value <= 40 for value in totals),
            "rows": rows,
        }

    return {
        "prototype": "native-contours-thin-plate-spline-v1",
        "regularization": regularization,
        "activity_start": max(0, activity_start),
        "prediction_transfers": summarize(prediction_rows),
        "manual_adjacent_transfers": summarize(adjacent_rows),
        "failures": failures,
    }


def evaluate_contour_retrieval(state_path: str | Path, activity_start: int = 0) -> dict[str, Any]:
    state_path = Path(state_path).resolve(strict=True)
    state = load_json(state_path)
    examples = state.get("examples", {})
    items = {item["id"]: item for item in state["items"]}
    ids = [item["id"] for item in state["items"]]
    item_index = {unique_id: index for index, unique_id in enumerate(ids)}
    matrix = state["distance_matrix"]
    activity = state.get("activity_log", [])
    selected = activity[max(0, activity_start) :]
    order = {entry["unique_id"]: index for index, entry in enumerate(activity)}
    frame_owner = {
        int(occurrence["frame"]): (unique_id, occurrence.get("tag"))
        for unique_id, item in items.items()
        for occurrence in item["occurrences"]
    }
    image_cache = {unique_id: read_png(item["source_png"]) for unique_id, item in items.items()}
    signatures = {unique_id: contour_signature(image) for unique_id, image in image_cache.items()}
    target_cache = {
        unique_id: opaque_global_pixels(read_png(example["target_png"]), example["target_position"])
        for unique_id, example in examples.items()
    }
    contour_cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
    difference_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def contour_pair(left: str, right: str) -> tuple[float, dict[str, Any]]:
        key = tuple(sorted((left, right)))
        if key not in contour_cache:
            contour_cache[key] = contour_signature_distance(signatures[left], signatures[right])
        return contour_cache[key]

    def target_difference(current: str, contributor: str) -> dict[str, Any]:
        key = current, contributor
        if key not in difference_cache:
            difference_cache[key] = best_translation_difference(target_cache[contributor], target_cache[current])
        return difference_cache[key]

    rows = []
    for entry in selected:
        current = entry["unique_id"]
        prior = [
            unique_id for unique_id, index in order.items()
            if index < order[current] and unique_id in examples
        ]
        if not prior:
            continue
        native = min(prior, key=lambda value: (
            matrix[item_index[current]][item_index[value]], value
        ))
        contour = min(prior, key=lambda value: (contour_pair(current, value)[0], value))
        neighbors: set[str] = set()
        for occurrence in items[current]["occurrences"]:
            frame = int(occurrence["frame"])
            tag = occurrence.get("tag")
            if not tag:
                continue
            for adjacent_frame in (frame - 1, frame + 1):
                adjacent_value = frame_owner.get(adjacent_frame)
                if adjacent_value and adjacent_value[1] == tag and adjacent_value[0] in prior:
                    neighbors.add(adjacent_value[0])
        adjacent = min(neighbors, key=lambda value: (contour_pair(current, value)[0], value)) if neighbors else None
        contour_score, contour_details = contour_pair(current, contour)
        row = {
            "current_id": current,
            "representative_frame": items[current]["first_frame"],
            "generation_method": entry.get("generation_method"),
            "native_candidate": native,
            "native_source_distance": matrix[item_index[current]][item_index[native]],
            "native_target_changed_pixels": target_difference(current, native)["total_changed"],
            "contour_candidate": contour,
            "contour_source_distance": round(contour_score, 6),
            "contour_details": contour_details,
            "contour_target_changed_pixels": target_difference(current, contour)["total_changed"],
        }
        if adjacent is not None:
            adjacent_score, _ = contour_pair(current, adjacent)
            row.update({
                "adjacent_candidate": adjacent,
                "adjacent_contour_distance": round(adjacent_score, 6),
                "adjacent_target_changed_pixels": target_difference(current, adjacent)["total_changed"],
            })
        rows.append(row)

    native_totals = [row["native_target_changed_pixels"] for row in rows]
    contour_totals = [row["contour_target_changed_pixels"] for row in rows]
    adjacent_rows = [row for row in rows if "adjacent_target_changed_pixels" in row]
    adjacent_totals = [row["adjacent_target_changed_pixels"] for row in adjacent_rows]
    return {
        "prototype": "native-contour-retrieval-v1",
        "activity_start": max(0, activity_start),
        "evaluated": len(rows),
        "seconds_are_reported_by_caller": True,
        "native_retrieval": {
            "median_target_changed_pixels": statistics.median(native_totals) if native_totals else None,
            "at_most_40_changed_pixels": sum(value <= 40 for value in native_totals),
        },
        "contour_retrieval": {
            "median_target_changed_pixels": statistics.median(contour_totals) if contour_totals else None,
            "at_most_40_changed_pixels": sum(value <= 40 for value in contour_totals),
            "wins_over_native": sum(contour < native for contour, native in zip(contour_totals, native_totals)),
            "losses_to_native": sum(native < contour for contour, native in zip(contour_totals, native_totals)),
            "ties_with_native": sum(native == contour for contour, native in zip(contour_totals, native_totals)),
            "same_candidate": sum(row["native_candidate"] == row["contour_candidate"] for row in rows),
        },
        "adjacent_contour_retrieval": {
            "count": len(adjacent_rows),
            "median_target_changed_pixels": statistics.median(adjacent_totals) if adjacent_totals else None,
            "at_most_40_changed_pixels": sum(value <= 40 for value in adjacent_totals),
            "wins_over_native": sum(
                row["adjacent_target_changed_pixels"] < row["native_target_changed_pixels"]
                for row in adjacent_rows
            ),
            "losses_to_native": sum(
                row["native_target_changed_pixels"] < row["adjacent_target_changed_pixels"]
                for row in adjacent_rows
            ),
        },
        "rows": rows,
    }
