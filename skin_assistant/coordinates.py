from __future__ import annotations


def global_to_crop(x: int, y: int, bbox: dict[str, int]) -> tuple[int, int]:
    return x - int(bbox["x"]), y - int(bbox["y"])


def crop_to_global(x: int, y: int, bbox: dict[str, int]) -> tuple[int, int]:
    return x + int(bbox["x"]), y + int(bbox["y"])


def propagate_position(
    occurrence_position: dict[str, int],
    initial_edit_position: dict[str, int],
    final_edit_position: dict[str, int],
) -> dict[str, int]:
    return {
        "x": int(occurrence_position["x"]) + int(final_edit_position["x"]) - int(initial_edit_position["x"]),
        "y": int(occurrence_position["y"]) + int(final_edit_position["y"]) - int(initial_edit_position["y"]),
    }
