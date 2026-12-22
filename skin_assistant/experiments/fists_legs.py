from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from skin_assistant.experiments.skintest_bakeoff import (
    BG, C, FLAG_BELOW, MARGIN, XX, YY, LayerModel, animation_groups, cel, composite, read_aseprite, render, sha256,
    with_flags)

DESCRIPTION = "Apply finished leg detailing to draft legs; compare forest, bands rule and checker script."
DARK, LIGHT = np.uint32(0xFF877E84), np.uint32(0xFFB7AD9B)
CHECK = np.uint32(0xFF00FF00)


def checker_mask(im: np.ndarray) -> np.ndarray:
    p = np.pad(im, 1)
    c = p[1:-1, 1:-1]
    nb = [p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]]
    core = (c != 0) & np.all([(n != 0) & (n != c) for n in nb], 0)
    tone = (im == DARK) | (im == LIGHT)
    ck = ndi.binary_dilation(ndi.binary_closing(core, np.ones((3, 3))), iterations=1) & tone
    lab, _ = ndi.label(ck)
    return ck & (np.bincount(lab.ravel())[lab] >= 6)


def is_finished(im: np.ndarray) -> bool:
    return np.count_nonzero(checker_mask(im)) > 10


def flatten(im: np.ndarray) -> np.ndarray:
    ck = checker_mask(im)
    tone = (im == DARK) | (im == LIGHT)
    return np.where(ck, DARK, np.where(tone, LIGHT, im)).astype(np.uint32)


def as_target(im: np.ndarray) -> np.ndarray:
    return np.where(checker_mask(im), CHECK, im).astype(np.uint32)


def draw_checker(img: np.ndarray) -> np.ndarray:
    return np.where(img == CHECK, np.where((YY + XX) % 2 == 0, LIGHT, DARK), img).astype(np.uint32)


def script_only(draft: np.ndarray) -> np.ndarray:
    return np.where(draft == DARK, CHECK, draft).astype(np.uint32)


def bands(draft: np.ndarray, period: int = 2, phase: int = 1, rim: bool = True) -> np.ndarray:
    out = script_only(draft)
    boot_all, dark = draft == LIGHT, draft == DARK
    lab, n = ndi.label(boot_all)
    for i in range(1, n + 1):
        boot = lab == i
        ys, xs = np.nonzero(boot)
        if len(ys) < 3:
            out[ys, xs] = DARK
            continue
        knee = boot & ndi.binary_dilation(dark)
        if knee.any():
            ky, kx = np.nonzero(knee)
            vy, vx = ys.mean() - ky.mean(), xs.mean() - kx.mean()
        else:
            _, vec = np.linalg.eigh(np.cov(np.stack([ys, xs])) + np.eye(2) * 1e-3)
            (vy, vx), ky, kx = vec[:, 1], ys, xs
        dy, dx = (int(np.sign(vy) or 1), 0) if abs(vy) >= abs(vx) else (0, int(np.sign(vx)))
        t = dy * ys + dx * xs
        light = (t - (dy * ky + dx * kx).min()) % period == phase
        out[ys, xs] = np.where(light, LIGHT, DARK)
    if rim:
        edge = ndi.distance_transform_cdt(draft != 0, metric="taxicab")
        out[(edge == 1) & boot_all] = DARK
    return out


BAND_SETTINGS = [(p, ph, r) for p in (2, 3) for ph in range(p) for r in (True, False)]


def signature(c: np.ndarray) -> np.ndarray:
    d = flatten(c)
    ys, xs = np.nonzero(d)
    cy, cx = int(ys.mean()), int(xs.mean())
    p = np.pad(d, 16)[cy:cy + 32, cx:cx + 32]
    return np.stack([p == DARK, p == LIGHT]).ravel()


def spread(cels: list[np.ndarray], k: int) -> list[np.ndarray]:
    sig = np.array([signature(c) for c in cels])
    pick, dist = [0], (sig != sig[0]).sum(1)
    while len(pick) < min(k, len(cels)):
        i = int(dist.argmax())
        pick.append(i)
        dist = np.minimum(dist, (sig != sig[i]).sum(1))
    return [cels[i] for i in pick]


def error(make, cels) -> float:
    wrong = area = 0
    for c in cels:
        truth = as_target(c)
        wrong += np.count_nonzero(make(flatten(c)) != truth)
        area += np.count_nonzero(truth)
    return wrong / max(area, 1)


def predict(model: LayerModel, draft: np.ndarray):
    out, conf = script_only(draft), np.ones(draft.shape, np.float32)
    if np.count_nonzero(draft) >= 3:
        look, lconf = model.lookup(draft)
        f, ys, xs = model.features(draft, look, lconf)
        proba = model.forest.predict_proba(f)
        out, conf = np.zeros_like(draft), np.zeros(draft.shape, np.float32)
        out[ys, xs] = model.scols[model.forest.classes_[proba.argmax(1)]]
        conf[ys, xs] = proba.max(1)
    domain = ndi.binary_dilation(draft != 0, iterations=MARGIN) | (out != 0)
    return out, conf, domain & (conf < FLAG_BELOW)


def train(cels: list[np.ndarray], limit: int) -> LayerModel:
    pick = cels if len(cels) <= limit else [cels[i] for i in np.linspace(0, len(cels) - 1, limit).astype(int)]
    return LayerModel([(flatten(c), as_target(c)) for c in pick])


def unique_finished(sprite: dict, layer: str, frames) -> dict[bytes, np.ndarray]:
    out = {}
    for f in frames:
        im = cel(sprite, layer, f)
        if im.any() and is_finished(im):
            out.setdefault(im.tobytes(), im)
    return out


def self_check():
    im = np.zeros((C, C), np.uint32)
    im[20:30, 20:30] = np.where((YY[20:30, 20:30] + XX[20:30, 20:30]) % 2, DARK, LIGHT)
    im[30:36, 20:30] = LIGHT
    im[32, 20:30] = DARK
    assert is_finished(im)
    flat = flatten(im)
    assert np.all(flat[21:29, 21:29] == DARK) and np.all(flat[33:36, 20:30] == LIGHT) and flat[32, 25] == LIGHT
    drawn = draw_checker(as_target(im))
    assert drawn[22, 22] == LIGHT and drawn[22, 23] == DARK and drawn[32, 25] == DARK
    b = bands(flat, period=2, phase=1, rim=True)
    assert b[31, 25] == DARK and b[32, 25] == LIGHT and b[33, 25] == DARK and b[34, 25] == LIGHT and b[32, 20] == DARK


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    src = Path("test_assets/updated_source")
    parser.add_argument("--finished", type=Path, nargs="+",
                        default=[src / "knight_base_sword.aseprite", src / "knight_base_fists.aseprite"],
                        help="files whose finished (checkered) cels are the examples")
    parser.add_argument("--target", type=Path, default=src / "knight_base_fists.aseprite")
    parser.add_argument("--layers", default="leftleg,rightleg")
    parser.add_argument("--examples", type=int, default=80, help="max training cels per layer")
    parser.add_argument("--out", type=Path, default=Path("test_assets/skin_work/fists_legs"))
    parser.add_argument("--curve", action="store_true", help="also print how error falls with 1..24 examples")
    args = parser.parse_args(argv)
    self_check()

    inputs = list(dict.fromkeys(args.finished + [args.target]))
    before = {p: sha256(p) for p in inputs}
    sprites = {p: read_aseprite(p) for p in inputs}
    tg = sprites[args.target]
    layers = args.layers.split(",")

    ref = sprites[args.finished[0]]
    groups = animation_groups(ref, "all")
    print(f"held-out check on {args.finished[0].name}: learn from even-numbered animations, predict odd-numbered")
    settings = {}
    for name in layers:
        tr = unique_finished(ref, name, [f for i, (_, fs) in enumerate(groups) if i % 2 == 0 for f in fs])
        te = unique_finished(ref, name, [f for i, (_, fs) in enumerate(groups) if i % 2 == 1 for f in fs])
        te = [c for k, c in te.items() if k not in tr]
        trl = list(tr.values())
        settings[name] = min(BAND_SETTINGS, key=lambda st: error(lambda d: bands(d, *st), trl))
        model = train(trl, args.examples)
        wrong = caught = flagged = area = 0
        for c in te:
            truth = as_target(c)
            out, _, fl = predict(model, flatten(c))
            bad = out != truth
            wrong += np.count_nonzero(bad)
            caught += np.count_nonzero(bad & fl)
            flagged += np.count_nonzero(fl)
            area += np.count_nonzero(truth)
        period, phase, rim = settings[name]
        print(f"   {name:9s} {len(te)} unseen cels | wrong pixels: script alone {error(script_only, te) * 100:4.1f}%,"
              f" bands {error(lambda d: bands(d, *settings[name]), te) * 100:4.1f}%,"
              f" learned {wrong / area * 100:4.1f}% ({caught / max(wrong, 1) * 100:.0f}% of its wrong pixels flagged)"
              f" | band rule picked: every {period} px, phase {phase}, rim {'on' if rim else 'off'}")
        if args.curve:
            biggest = max((fs for i, (_, fs) in enumerate(groups) if i % 2 == 0),
                          key=lambda fs: len(unique_finished(ref, name, fs)))
            one_anim = list(unique_finished(ref, name, biggest).values())
            print(f"      learning curve (wrong pixels on the same unseen cels):")
            for k in (1, 2, 4, 6, 12, 24):
                same = LayerModel([(flatten(c), as_target(c)) for c in one_anim[:k]])
                wide = LayerModel([(flatten(c), as_target(c)) for c in spread(trl, k)])
                print(f"        {k:2d} examples: from one animation {error(lambda d: predict(same, d)[0], te) * 100:4.1f}%"
                      f" | spread across angles {error(lambda d: predict(wide, d)[0], te) * 100:4.1f}%")

    preds = {}
    for name in layers:
        examples = {}
        for p in args.finished:
            examples.update(unique_finished(sprites[p], name, range(sprites[p]["frames"])))
        model = train(list(examples.values()), args.examples)
        cache = {}
        for stage in ("learned", "bands"):
            (args.out / "layers" / stage / name).mkdir(parents=True, exist_ok=True)
        for f in range(tg["frames"]):
            im = cel(tg, name, f)
            if not im.any() or is_finished(im):
                continue
            key = im.tobytes()
            if key not in cache:
                out, _, fl = predict(model, im)
                cache[key] = {"script only": draw_checker(script_only(im)), "learned": draw_checker(out),
                              "bands": draw_checker(bands(im, *settings[name])), "flags": fl}
            preds[(name, f)] = cache[key]
            for stage in ("learned", "bands"):
                rgba = cache[key][stage].view(np.uint8).reshape(C, C, 4)
                Image.fromarray(rgba, "RGBA").save(args.out / "layers" / stage / name / f"{name}_{f:03d}.png")
        n = sum(1 for k in preds if k[0] == name)
        print(f"   {name:9s} learned from {len(examples)} finished cels (used {min(len(examples), args.examples)});"
              f" predicted {len(cache)} unique drafts on {n} frames")

    all_layers = [n for n in tg["layers"] if any((n, f) in tg["cels"] for f in range(tg["frames"]))]

    def frame_rgb(f, stage):
        def pick(n):
            return preds[(n, f)][stage] if (n, f) in preds and stage else cel(tg, n, f)
        return composite([(pick(n), tg["cels"][(n, f)][1], tg["cels"][(n, f)][2])
                          for n in all_layers if (n, f) in tg["cels"]])

    (args.out / "gifs").mkdir(parents=True, exist_ok=True)
    (args.out / "ablation").mkdir(parents=True, exist_ok=True)
    written = 0
    none = np.zeros((C, C), bool)
    for gi, (tag, frames) in enumerate(animation_groups(tg, "all")):
        if not any((n, f) in preds for n in layers for f in frames):
            continue
        rows = {"base": [frame_rgb(f, None) for f in frames]}
        for stage in ("script only", "learned", "bands"):
            rows[stage] = [frame_rgb(f, stage) for f in frames]
        rows["flags"] = [with_flags(rows["learned"][i], np.any([preds[(n, f)]["flags"] if (n, f) in preds else none
                                                                 for n in layers], 0)) for i, f in enumerate(frames)]
        ink = np.any([np.any(np.abs(r - BG) > 0, 2) for v in rows.values() for r in v], 0)
        ys, xs = np.nonzero(ink)
        box = (max(ys.min() - 4, 0), min(ys.max() + 5, C), max(xs.min() - 4, 0), min(xs.max() + 5, C))
        stem = f"{gi:02d}_{tag.replace(' ', '_')}"
        render(args.out / "gifs" / f"{stem}.gif", args.out / "ablation" / f"{stem}.png", frames, rows, box,
               tg["durations"], panels=("base", "learned", "bands"))
        written += 1
    print(f"wrote {written} animations with draft legs to {args.out / 'gifs'}; per-frame leg PNGs in {args.out / 'layers'}")

    for p in inputs:
        assert sha256(p) == before[p], f"{p} changed during the run"
    print(f"inputs unchanged (sha256 checked): {', '.join(p.name for p in inputs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
