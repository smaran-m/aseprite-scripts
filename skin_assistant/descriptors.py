from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, asdict
from functools import lru_cache
from math import sqrt
from typing import Iterable

from .png import RGBAImage


Point = tuple[int, int]


@dataclass(frozen=True)
class Descriptor:
    width: int
    height: int
    opaque_pixels: int
    fill_ratio: float
    centroid_x: float
    centroid_y: float
    boundary_ratio: float
    component_count: int
    hole_count: int
    palette_size: int

    def as_json(self) -> dict[str, int | float]:
        return asdict(self)


@lru_cache(maxsize=2048)
def opaque_points(image: RGBAImage) -> frozenset[Point]:
    return frozenset({
        (x, y)
        for y in range(image.height)
        for x in range(image.width)
        if image.pixels[(y * image.width + x) * 4 + 3] > 0
    })


def _components(points: set[Point]) -> int:
    remaining = set(points)
    count = 0
    while remaining:
        count += 1
        queue = [remaining.pop()]
        while queue:
            x, y = queue.pop()
            for neighbor in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    queue.append(neighbor)
    return count


def _holes(points: set[Point], width: int, height: int) -> int:
    transparent = {(x, y) for y in range(height) for x in range(width)} - points
    outside: set[Point] = set()
    queue: deque[Point] = deque(
        p for p in transparent if p[0] in (0, width - 1) or p[1] in (0, height - 1)
    )
    while queue:
        point = queue.popleft()
        if point in outside or point not in transparent:
            continue
        outside.add(point)
        x, y = point
        queue.extend(((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)))
    return _components(transparent - outside)


@lru_cache(maxsize=2048)
def descriptor(image: RGBAImage) -> Descriptor:
    points = opaque_points(image)
    count = len(points)
    if count:
        cx = sum(x for x, _ in points) / count / max(1, image.width - 1)
        cy = sum(y for _, y in points) / count / max(1, image.height - 1)
    else:
        cx = cy = 0.0
    boundary = sum(
        1
        for x, y in points
        if any((x + dx, y + dy) not in points for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)))
    )
    colors = {
        image.pixels[i : i + 4]
        for i in range(0, len(image.pixels), 4)
        if image.pixels[i + 3] > 0
    }
    return Descriptor(
        width=image.width,
        height=image.height,
        opaque_pixels=count,
        fill_ratio=count / (image.width * image.height),
        centroid_x=cx,
        centroid_y=cy,
        boundary_ratio=boundary / max(1, count),
        component_count=_components(points),
        hole_count=_holes(points, image.width, image.height),
        palette_size=len(colors),
    )


@lru_cache(maxsize=2048)
def _palette_roles(image: RGBAImage) -> dict[Point, int]:
    colors: list[tuple[int, int, int, int]] = []
    for i in range(0, len(image.pixels), 4):
        rgba = tuple(image.pixels[i : i + 4])
        if rgba[3] > 0:
            colors.append(rgba)  # type: ignore[arg-type]
    frequencies = Counter(colors)
    ordered = sorted(
        frequencies,
        key=lambda c: (-frequencies[c], round(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]), c),
    )
    role = {color: index + 1 for index, color in enumerate(ordered)}
    result: dict[Point, int] = {}
    for y in range(image.height):
        for x in range(image.width):
            i = (y * image.width + x) * 4
            rgba = tuple(image.pixels[i : i + 4])
            if rgba[3] > 0:
                result[(x, y)] = role[rgba]  # type: ignore[index]
    return result


def _shift(points: Iterable[Point], dx: int, dy: int) -> set[Point]:
    return {(x + dx, y + dy) for x, y in points}


def _mean_manhattan_distance(queries: set[Point] | frozenset[Point], sources: set[Point] | frozenset[Point]) -> float:
    min_x = min(x for x, _ in queries | sources)
    max_x = max(x for x, _ in queries | sources)
    min_y = min(y for _, y in queries | sources)
    max_y = max(y for _, y in queries | sources)
    queue: deque[Point] = deque(sources)
    distances = {point: 0 for point in sources}
    while queue:
        x, y = queue.popleft()
        distance = distances[(x, y)] + 1
        for neighbor in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            nx, ny = neighbor
            if nx < min_x or nx > max_x or ny < min_y or ny > max_y or neighbor in distances:
                continue
            distances[neighbor] = distance
            queue.append(neighbor)
    return sum(distances[point] for point in queries) / len(queries)


def _chamfer(a: set[Point] | frozenset[Point], b: set[Point] | frozenset[Point], scale: float) -> float:
    if not a and not b:
        return 0.0
    if not a or not b:
        return 1.0
    forward = _mean_manhattan_distance(a, b)
    backward = _mean_manhattan_distance(b, a)
    return min(1.0, (forward + backward) / (2.0 * max(1.0, scale)))


def image_distance(left: RGBAImage, right: RGBAImage, translation_radius: int = 2) -> tuple[float, dict[str, float | int]]:
    a = opaque_points(left)
    b = opaque_points(right)
    roles_a = _palette_roles(left)
    roles_b = _palette_roles(right)
    center_dx = round((left.width - right.width) / 2)
    center_dy = round((left.height - right.height) / 2)
    best: tuple[float, int, int, float, float] | None = None
    for dy in range(center_dy - translation_radius, center_dy + translation_radius + 1):
        for dx in range(center_dx - translation_radius, center_dx + translation_radius + 1):
            shifted_b = _shift(b, dx, dy)
            union = a | shifted_b
            shape = 0.0 if not union else 1.0 - len(a & shifted_b) / len(union)
            overlap = a & shifted_b
            if overlap:
                mismatches = sum(roles_a[p] != roles_b[(p[0] - dx, p[1] - dy)] for p in overlap)
                palette = mismatches / len(overlap)
            else:
                palette = 1.0
            score = 0.72 * shape + 0.18 * palette + 0.10 * (abs(dx - center_dx) + abs(dy - center_dy)) / max(1, 2 * translation_radius)
            if best is None or score < best[0]:
                best = (score, dx, dy, shape, palette)
    assert best is not None
    _, dx, dy, shape, palette = best
    shifted_b = _shift(b, dx, dy)
    chamfer = _chamfer(a, shifted_b, max(left.width, left.height, right.width, right.height))
    da, db = descriptor(left), descriptor(right)
    topology = min(1.0, (abs(da.component_count - db.component_count) + abs(da.hole_count - db.hole_count)) / 3)
    size = abs(left.width - right.width) / max(left.width, right.width) + abs(left.height - right.height) / max(left.height, right.height)
    total = min(1.0, 0.55 * shape + 0.18 * chamfer + 0.12 * palette + 0.10 * topology + 0.05 * min(1.0, size))
    return total, {
        "shape_iou_distance": round(shape, 6),
        "chamfer_distance": round(chamfer, 6),
        "palette_role_distance": round(palette, 6),
        "topology_distance": round(topology, 6),
        "size_distance": round(min(1.0, size), 6),
        "translation_x": dx,
        "translation_y": dy,
    }


@lru_cache(maxsize=512)
def _fast_arrays(image: RGBAImage):
    import numpy as np

    rgba = np.frombuffer(image.pixels, dtype=np.uint8).reshape(image.height, image.width, 4)
    mask = rgba[:, :, 3] > 0
    roles = np.zeros((image.height, image.width), dtype=np.int16)
    for (x, y), role in _palette_roles(image).items():
        roles[y, x] = role
    return mask, roles


def image_distance_fast(
    left: RGBAImage,
    right: RGBAImage,
    translation_radius: int = 2,
) -> tuple[float, dict[str, float | int]]:
    try:
        import numpy as np
    except ImportError:
        return image_distance(left, right, translation_radius)

    mask_a, roles_a = _fast_arrays(left)
    mask_b, roles_b = _fast_arrays(right)
    center_dx = round((left.width - right.width) / 2)
    center_dy = round((left.height - right.height) / 2)
    best: tuple[float, int, int, float, float] | None = None
    count_a = int(np.count_nonzero(mask_a))
    count_b = int(np.count_nonzero(mask_b))
    for dy in range(center_dy - translation_radius, center_dy + translation_radius + 1):
        for dx in range(center_dx - translation_radius, center_dx + translation_radius + 1):
            x0, x1 = max(0, dx), min(left.width, dx + right.width)
            y0, y1 = max(0, dy), min(left.height, dy + right.height)
            if x0 < x1 and y0 < y1:
                left_mask = mask_a[y0:y1, x0:x1]
                right_mask = mask_b[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
                intersection = left_mask & right_mask
                overlap_count = int(np.count_nonzero(intersection))
            else:
                intersection = None
                overlap_count = 0
            union_count = count_a + count_b - overlap_count
            shape = 0.0 if union_count == 0 else 1.0 - overlap_count / union_count
            if overlap_count:
                left_roles = roles_a[y0:y1, x0:x1]
                right_roles = roles_b[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
                assert intersection is not None
                palette = float(np.count_nonzero(
                    left_roles[intersection] != right_roles[intersection]
                )) / overlap_count
            else:
                palette = 1.0
            score = 0.72 * shape + 0.18 * palette + 0.10 * (
                abs(dx - center_dx) + abs(dy - center_dy)
            ) / max(1, 2 * translation_radius)
            if best is None or score < best[0]:
                best = score, dx, dy, shape, palette
    assert best is not None
    _, dx, dy, shape, palette = best
    points_a = np.argwhere(mask_a).astype(np.int32)
    points_b = np.argwhere(mask_b).astype(np.int32)
    if len(points_a) == 0 and len(points_b) == 0:
        chamfer = 0.0
    elif len(points_a) == 0 or len(points_b) == 0:
        chamfer = 1.0
    else:
        shifted_b = points_b + np.asarray((dy, dx), dtype=np.int32)
        distances = np.abs(points_a[:, None, :] - shifted_b[None, :, :]).sum(axis=2)
        forward = float(distances.min(axis=1).mean())
        backward = float(distances.min(axis=0).mean())
        chamfer = min(1.0, (forward + backward) / (
            2.0 * max(left.width, left.height, right.width, right.height)
        ))
    da, db = descriptor(left), descriptor(right)
    topology = min(1.0, (
        abs(da.component_count - db.component_count) + abs(da.hole_count - db.hole_count)
    ) / 3)
    size = abs(left.width - right.width) / max(left.width, right.width) + abs(
        left.height - right.height
    ) / max(left.height, right.height)
    total = min(1.0, 0.55 * shape + 0.18 * chamfer + 0.12 * palette + 0.10 * topology + 0.05 * min(1.0, size))
    return total, {
        "shape_iou_distance": round(shape, 6),
        "chamfer_distance": round(chamfer, 6),
        "palette_role_distance": round(palette, 6),
        "topology_distance": round(topology, 6),
        "size_distance": round(min(1.0, size), 6),
        "translation_x": dx,
        "translation_y": dy,
    }


def effort_cost(desc: Descriptor) -> float:
    boundary_pixels = desc.boundary_ratio * desc.opaque_pixels
    return max(1.0, sqrt(max(1, desc.opaque_pixels)) + 0.15 * boundary_pixels + 1.5 * desc.component_count)
