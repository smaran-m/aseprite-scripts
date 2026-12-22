from __future__ import annotations

import argparse
import hashlib
import struct
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from sklearn.ensemble import ExtraTreesClassifier

DESCRIPTION = "Carry a painted skin onto every frame of a master sprite (lookup, forest, rigid copies, flags)."

C = 128
MARGIN = 3
WIN = 3
RIGID_TOL = 0.05
FLAG_BELOW = 0.6
SMEAR = 2.5
STAGES = ("lookup", "+forest", "full")
BG = (40, 40, 52)
YY, XX = np.mgrid[0:C, 0:C]


def read_aseprite(path: Path) -> dict:
    d = path.read_bytes()
    nframes, _, _, depth = struct.unpack_from("<HHHH", d, 6)
    if depth not in (8, 32):
        raise ValueError(f"{path}: only indexed and RGBA sprites are supported")
    transparent = d[28]
    layers, tags, raw, pal, durations, hidden, path = [], [], {}, {}, [], set(), []
    off = 128
    for frame in range(nframes):
        fbytes, _, old_n, duration = struct.unpack_from("<IHHH", d, off)
        durations.append(duration)
        n = struct.unpack_from("<I", d, off + 12)[0] or old_n
        p = off + 16
        for _ in range(n):
            size, kind = struct.unpack_from("<IH", d, p)
            b = p + 6
            if kind == 0x2004:
                flags, _, level = struct.unpack_from("<HHH", d, b)
                nl = struct.unpack_from("<H", d, b + 16)[0]
                path = path[:level] + [d[b + 18:b + 18 + nl].decode()]
                layers.append("/".join(path))
                if not flags & 1 or "/".join(path[:-1]) in hidden:
                    hidden.add(layers[-1])
            elif kind == 0x2019:
                _, first, last = struct.unpack_from("<III", d, b)
                q = b + 20
                for i in range(first, last + 1):
                    flags = struct.unpack_from("<H", d, q)[0]
                    pal[i] = tuple(d[q + 2:q + 6])
                    q += 6
                    if flags & 1:
                        q += 2 + struct.unpack_from("<H", d, q)[0]
            elif kind == 0x0004 and not pal:
                packets = struct.unpack_from("<H", d, b)[0]
                q, i = b + 2, 0
                for _ in range(packets):
                    i += d[q]
                    count = d[q + 1] or 256
                    q += 2
                    for _ in range(count):
                        pal[i] = tuple(d[q:q + 3]) + (255,)
                        q += 3
                        i += 1
            elif kind == 0x2018:
                q = b + 10
                for _ in range(struct.unpack_from("<H", d, b)[0]):
                    start, end = struct.unpack_from("<HH", d, q)
                    q += 17
                    nl = struct.unpack_from("<H", d, q)[0]
                    tags.append((d[q + 2:q + 2 + nl].decode(), start, end))
                    q += 2 + nl
            elif kind == 0x2005:
                li, x, y, opacity, cel_type, z = struct.unpack_from("<HhhBHh", d, b)
                q = b + 16
                if cel_type == 2:
                    w, h = struct.unpack_from("<HH", d, q)
                    px = np.frombuffer(zlib.decompress(d[q + 4:p + size]), np.uint8).reshape(h, w, depth // 8)
                    raw[(li, frame)] = (x, y, px, opacity, z)
                elif cel_type == 1:
                    link = struct.unpack_from("<H", d, q)[0]
                    if (li, link) in raw:
                        raw[(li, frame)] = (x, y, raw[(li, link)][2], opacity, z)
            p += size
        off += fbytes
    lut = np.zeros((256, 4), np.uint8)
    for i, colour in pal.items():
        lut[i] = colour
    lut[transparent] = 0
    cels = {}
    for (li, frame), (x, y, px, opacity, z) in raw.items():
        rgba = lut[px[..., 0]] if depth == 8 else px.copy()
        rgba[rgba[..., 3] == 0] = 0
        canvas = np.zeros((C, C, 4), np.uint8)
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + rgba.shape[1], C), min(y + rgba.shape[0], C)
        if x1 > x0 and y1 > y0:
            canvas[y0:y1, x0:x1] = rgba[y0 - y:y1 - y, x0 - x:x1 - x]
        cels[(layers[li], frame)] = (canvas.view(np.uint32)[..., 0], opacity, li + z + z * 1e-3)
    return {"layers": layers, "tags": tags, "cels": cels, "frames": nframes, "durations": durations,
            "hidden": hidden, "palette": [tuple(lut[i]) for i in sorted(pal)]}


def animation_groups(sprite: dict, wanted: str) -> list[tuple[str, list[int]]]:
    tags = sprite["tags"]
    if wanted != "all":
        names = set(wanted.split(","))
        return [(n, list(range(a, b + 1))) for n, a, b in tags if n in names]
    groups, seen = [], set()
    for n, a, b in tags:
        inside = any((a2, b2) != (a, b) and a2 <= a and b <= b2 for _, a2, b2 in tags)
        if not inside and (a, b) not in seen:
            seen.add((a, b))
            groups.append((n, list(range(a, b + 1))))
    covered = {f for _, fs in groups for f in fs}
    rest = [f for f in range(sprite["frames"]) if f not in covered]
    return groups + ([("untagged", rest)] if rest else [])


def cel(sprite: dict, name: str, frame: int) -> np.ndarray:
    hit = sprite["cels"].get((name, frame))
    return hit[0] if hit is not None else np.zeros((C, C), np.uint32)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def centroid(img: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(img)
    return ys.mean(), xs.mean()


def warp(img, cy, cx, angle, flip, ty, tx):
    t = np.deg2rad(angle)
    dy, dx = YY - ty, XX - tx
    if flip:
        dx = -dx
    sy = np.rint(cy + np.cos(t) * dy - np.sin(t) * dx).astype(int)
    sx = np.rint(cx + np.sin(t) * dy + np.cos(t) * dx).astype(int)
    ok = (sy >= 0) & (sy < C) & (sx >= 0) & (sx < C)
    out = np.zeros_like(img)
    out[ok] = img[sy[ok], sx[ok]]
    return out


def rigid_fit(pairs, base):
    area = np.count_nonzero(base)
    if area < 3:
        return None
    ty, tx = centroid(base)
    best = None
    for src, skin in pairs:
        n = np.count_nonzero(src)
        if n < 3 or abs(n - area) > RIGID_TOL * area:
            continue
        cy, cx = centroid(src)
        coarse = sorted((np.count_nonzero(warp(src, cy, cx, a, fl, ty, tx) != base), a, fl)
                        for fl in (False, True) for a in range(0, 360, 15))[:3]
        for _, a, fl in coarse:
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    e = np.count_nonzero(warp(src, cy, cx, a, fl, ty + dy, tx + dx) != base)
                    if best is None or e < best[0]:
                        best = (e, src, skin, (cy, cx, a, fl, ty + dy, tx + dx))
    if best is None or best[0] > RIGID_TOL * area:
        return None
    e, src, skin, params = best
    return e / area, warp(skin, *params), warp(src, *params)


class LayerModel:
    def __init__(self, pairs: list[tuple[np.ndarray, np.ndarray]], use_forest: bool = True):
        self.pairs, self.use_forest = pairs, use_forest
        votes: dict[int, Counter] = {}
        for base, skin in pairs:
            m = base != 0
            for b, s in zip(base[m].tolist(), skin[m].tolist()):
                votes.setdefault(b, Counter())[s] += 1
        self.table = {b: (c.most_common(1)[0][0], c.most_common(1)[0][1] / sum(c.values())) for b, c in votes.items()}
        self.bcols = np.unique(np.concatenate([b.ravel() for b, _ in pairs]))
        self.scols = np.unique(np.concatenate([s.ravel() for _, s in pairs]))
        X, y = [], []
        for base, skin in (pairs if use_forest else []):
            if np.count_nonzero(base) < 3:
                continue
            cy, cx = centroid(base)
            for flip in (False, True):
                for angle in (-30, -15, 0, 15, 30):
                    b, s = (warp(i, cy, cx, angle, flip, cy, cx) for i in (base, skin))
                    if np.count_nonzero(b) < 3:
                        continue
                    f, ys, xs = self.features(b, *self.lookup(b))
                    X.append(f)
                    y.append(np.searchsorted(self.scols, s[ys, xs]))
        self.forest = ExtraTreesClassifier(n_estimators=100, n_jobs=-1, random_state=0).fit(
            np.concatenate(X), np.concatenate(y)) if X else None

    def lookup(self, base):
        out, conf = np.zeros_like(base), np.zeros(base.shape, np.float32)
        for b, (s, c) in self.table.items():
            m = base == b
            out[m], conf[m] = s, c
        return out, conf

    def features(self, base, look, lconf):
        m = base != 0
        ys, xs = np.nonzero(ndi.binary_dilation(m, iterations=MARGIN))
        k = len(self.bcols)
        bid = np.searchsorted(self.bcols, base)
        bid[self.bcols[np.minimum(bid, k - 1)] != base] = k
        pad = np.pad(bid, WIN)
        win = np.stack([pad[ys + WIN + dy, xs + WIN + dx]
                        for dy in range(-WIN, WIN + 1) for dx in range(-WIN, WIN + 1)], 1)
        shade = (win[:, :, None] == np.arange(k + 1)).reshape(len(ys), -1)
        lhot = np.searchsorted(self.scols, look[ys, xs])[:, None] == np.arange(len(self.scols))
        sd = (ndi.distance_transform_edt(m) - ndi.distance_transform_edt(~m))[ys, xs]
        my, mx = np.nonzero(m)
        cy, cx, s = my.mean(), mx.mean(), np.sqrt(len(my))
        ev, vec = np.linalg.eigh(np.cov(np.stack([mx - cx, my - cy])) + np.eye(2) * 1e-3)
        ax = vec[:, 1] if vec[1, 1] >= 0 else -vec[:, 1]
        one = np.ones(len(ys))
        geo = np.stack([
            sd, (xs - cx) / s, (ys - cy) / s,
            (xs - mx.min()) / (np.ptp(mx) + 1), (ys - my.min()) / (np.ptp(my) + 1),
            ((xs - cx) * ax[0] + (ys - cy) * ax[1]) / s, ((ys - cy) * ax[0] - (xs - cx) * ax[1]) / s,
            one * s, one * np.sqrt(ev[1] / ev[0]), lconf[ys, xs],
        ], 1)
        return np.concatenate([shade, lhot, geo], 1).astype(np.float32), ys, xs

    def predict(self, base):
        look, lconf = self.lookup(base)
        if self.use_forest:
            forest, fconf = np.zeros_like(base), np.zeros(base.shape, np.float32)
        else:
            forest, fconf = look.copy(), lconf.copy()
        if self.forest is not None and np.count_nonzero(base) >= 3:
            f, ys, xs = self.features(base, look, lconf)
            proba = self.forest.predict_proba(f)
            forest[ys, xs] = self.scols[self.forest.classes_[proba.argmax(1)]]
            fconf[ys, xs] = proba.max(1)
        full, conf = forest.copy(), fconf.copy()
        fit = rigid_fit(self.pairs, base)
        if fit:
            sure = ~ndi.binary_dilation(fit[2] != base, iterations=1)
            full[sure], conf[sure] = fit[1][sure], 1.0
        domain = (ndi.binary_dilation(base != 0, iterations=MARGIN) if self.use_forest else base != 0) | (full != 0)
        stages = {"lookup": (look, lconf), "+forest": (forest, fconf), "full": (full, conf)}
        return stages, domain & (conf < FLAG_BELOW), (fit[0] if fit else None)


def composite(cels) -> np.ndarray:
    out = np.empty((C, C, 3), np.float32)
    out[:] = BG
    for img, opacity, _ in sorted(cels, key=lambda c: c[2]):
        px = img.view(np.uint8).reshape(C, C, 4).astype(np.float32)
        a = px[..., 3:] / 255 * opacity / 255
        out = px[..., :3] * a + out * (1 - a)
    return out


def with_flags(rgb, flags):
    out = rgb.copy()
    out[flags] = out[flags] * 0.3 + np.array([255, 0, 0]) * 0.7
    return out


def crop_scale(rgb, box, scale):
    y0, y1, x0, x1 = box
    return Image.fromarray(rgb[y0:y1, x0:x1].astype(np.uint8)).resize(
        ((x1 - x0) * scale, (y1 - y0) * scale), Image.NEAREST)


def render(gif_path: Path, sheet_path: Path, frames, rows: dict[str, list[np.ndarray]], box, durations,
           panels=("base", "full", "flags")):
    scale, head = 4, 14
    gif = []
    for i in range(len(frames)):
        tiles = [crop_scale(rows[p][i], box, scale) for p in panels]
        w, h = tiles[0].size
        img = Image.new("RGB", (w * len(tiles) + 2 * (len(tiles) - 1), h + head), (20, 20, 26))
        draw = ImageDraw.Draw(img)
        for j, (label, tile) in enumerate(zip(panels, tiles)):
            img.paste(tile, (j * (w + 2), head))
            draw.text((j * (w + 2) + 3, 1), f"{label}  f{frames[i]}", fill=(230, 230, 230))
        gif.append(img)
    gif[0].save(gif_path, save_all=True, append_images=gif[1:],
                duration=[durations[f] for f in frames], loop=0)
    scale, left = 3, 60
    tiles = {k: [crop_scale(v, box, scale) for v in rows[k]] for k in rows}
    w, h = tiles["base"][0].size
    sheet = Image.new("RGB", (left + len(frames) * (w + 2), len(rows) * (h + 2) + head), (20, 20, 26))
    draw = ImageDraw.Draw(sheet)
    for j, f in enumerate(frames):
        draw.text((left + j * (w + 2) + 2, 1), f"f{f}", fill=(230, 230, 230))
    for r, (label, row) in enumerate(tiles.items()):
        draw.text((3, head + r * (h + 2) + 3), label, fill=(230, 230, 230))
        for j, tile in enumerate(row):
            sheet.paste(tile, (left + j * (w + 2), head + r * (h + 2)))
    sheet.save(sheet_path)


def score_rows(results):
    area = sum(max(np.count_nonzero(t), 1) for _, _, t in results)
    for stage in STAGES:
        wrong = sum(np.count_nonzero(s[stage][0] != t) for s, _, t in results)
        line = f"      {stage:8s} {wrong / area * 100:5.1f}% of skin pixels wrong"
        if stage == "full":
            caught = sum(np.count_nonzero((s[stage][0] != t) & f) for s, f, t in results)
            flagged = sum(np.count_nonzero(f) for _, f, _ in results)
            line += f" | {caught / max(wrong, 1) * 100:.0f}% of the wrong pixels were flagged, {flagged} px flagged in total"
        print(line)


def suggest_frames(st, cands, layers, n) -> list[int]:
    def sig(sprite, f):
        masks, areas = [], []
        for name in layers:
            m = (cel(sprite, name, f) != 0) & (name not in sprite["hidden"])
            areas.append(np.count_nonzero(m))
            if m.any():
                ys, xs = np.nonzero(m)
                cy, cx = int(ys.mean()), int(xs.mean())
                m = np.pad(m, 16)[cy:cy + 32, cx:cx + 32]
            else:
                m = np.zeros((32, 32), bool)
            masks.append(m.ravel())
        return np.array(masks), np.array(areas)

    def dist_to(sig_):
        return ((sigs != sig_).sum(2) / np.maximum((sigs | sig_).sum(2), 1)).sum(1)

    ref, ref_area = sig(st, 0)
    sigs, areas = map(np.array, zip(*(sig(s, f) for s, f in cands)))
    ok = (areas <= SMEAR * np.maximum(ref_area, 1)).all(1) & (areas.sum(1) >= ref_area.sum() / 2)
    dist = np.where(ok, dist_to(ref), -1.0)
    picks = []
    for _ in range(n):
        i = int(dist.argmax())
        picks.append(i)
        dist = np.minimum(dist, dist_to(sigs[i]))
    return picks


def self_check():
    base = np.zeros((C, C), np.uint32)
    base[40:60, 50:54] = 1
    base[56:60, 54:64] = 2
    skin = np.where(base == 1, 7, np.where(base == 2, 9, 0)).astype(np.uint32)
    skin[38:40, 50:54] = 5
    moved = warp(base, *centroid(base), 0, True, 70, 70)
    err, skin_out, _ = rigid_fit([(base, skin)], moved)
    assert err == 0 and np.array_equal(skin_out != 0, warp(skin, *centroid(base), 0, True, 70, 70) != 0)
    assert np.all(skin_out[moved == 1] == 7) and np.count_nonzero(skin_out == 5) == 8


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--skintest", type=Path, default=Path("test_assets/updated_source/knight-skintest.aseprite"))
    parser.add_argument("--master", type=Path, default=Path("test_assets/updated_source/knight_base_sword.aseprite"))
    parser.add_argument("--skins", type=int, nargs="+", default=[4, 3])
    parser.add_argument("--tags", default="all", help="'all' or comma-separated tag names")
    parser.add_argument("--template", type=Path, help="skin template (from make_template) painted with ONE skin from"
                        " --skins; its frames become extra examples, and each is also scored leave-one-out")
    parser.add_argument("--no-forest", action="store_true",
                        help="no ML: recolour lookup + rigid copies only (the forest stage repeats the lookup)")
    parser.add_argument("--suggest", type=int, default=0,
                        help="print this many master frames worth painting (most unlike what is covered), then exit")
    parser.add_argument("--out", type=Path, default=Path("test_assets/skin_work/bakeoff"))
    args = parser.parse_args(argv)
    self_check()
    use_forest = not args.no_forest

    inputs = [args.skintest, args.master] + ([args.template] if args.template else [])
    before = {p: sha256(p) for p in inputs}
    st, ms = read_aseprite(args.skintest), read_aseprite(args.master)
    groups = animation_groups(ms, args.tags)
    frames = sorted({f for _, fs in groups for f in fs})
    layers = [n for n in st["layers"] if (n, 0) in st["cels"] and n in ms["layers"]]
    print(f"{len(frames)} target frames in {len(groups)} animations from {args.master.name}; layers: {', '.join(layers)}")
    painted = {}
    if args.template:
        tp = read_aseprite(args.template)
        painted = {n: [(cel(tp, f"base/{n}", f), cel(tp, f"skin/{n}", f)) for f in range(tp["frames"])
                       if cel(tp, f"skin/{n}", f).any()] for n in layers}
        print(f"template: {tp['frames']} frames; painted cels per layer: "
              + ", ".join(f"{n} {len(p)}" for n, p in painted.items()))

    if args.suggest:
        picks = [frames[i] for i in suggest_frames(st, [(ms, f) for f in frames], layers, args.suggest)]
        tags = {f: t for t, fs in groups for f in fs}
        print(f"paint these {len(picks)} frames: {','.join(map(str, picks))}  ("
              + ", ".join(f"{f} {tags.get(f, '')}" for f in picks) + ")")
        print("frames whose cel the rigid copy could place (shift/flip/rotate within 5%), per layer:")
        for name in layers:
            solo = [(cel(st, name, 0),) * 2]
            more = solo + [(cel(ms, name, g),) * 2 for g in picks if (name, g) in ms["cels"]]
            cover = {key: [rigid_fit(p, b) is not None for p in (solo, more)]
                     for key, b in {cel(ms, name, f).tobytes(): cel(ms, name, f) for f in frames}.items()}
            hits = np.sum([cover[cel(ms, name, f).tobytes()] for f in frames], 0)
            print(f"   {name:13s} skin-test pose only {hits[0]:3d}/{len(frames)}  ->  with these frames too {hits[1]:3d}")
        return 0

    for k in args.skins:
        out = args.out / f"skin{k}"
        for sub in ("layers", "gifs", "ablation"):
            (out / sub).mkdir(parents=True, exist_ok=True)
        print(f"\n=== skin {k}")
        for n in st["layers"]:
            if (n, k) in st["cels"] and n not in layers:
                print(f"   not covered: '{n}' has {np.count_nonzero(cel(st, n, k))} skin px with no base layer to follow")
        preds, round1 = {}, []
        for name in layers:
            pair = (cel(st, name, 0), cel(st, name, k))
            extra = painted.get(name, [])
            model = LayerModel([pair] + extra, use_forest)
            if extra:
                solo = LayerModel([pair], use_forest)
                round1 += [solo.predict(b)[:2] + (s,) for b, s in extra]
            own = model.predict(pair[0])[0]["+forest"][0]
            area = max(np.count_nonzero(pair[1]), 1)
            rigid, cache = 0, {}
            for f in frames:
                base = cel(ms, name, f)
                key = base.tobytes()
                if key not in cache:
                    cache[key] = model.predict(base)
                preds[(name, f)] = cache[key]
                rigid += preds[(name, f)][2] is not None
            flagged = np.median([np.count_nonzero(preds[(name, f)][1]) for f in frames])
            print(f"   {name:13s} {'forest' if use_forest else 'lookup'} on its own example: {np.count_nonzero(own != pair[1]) / area * 100:4.1f}% wrong"
                  f" | rigid placement used on {rigid}/{len(frames)} frames | median {flagged:.0f} px flagged/frame")
            layer_dir = out / "layers" / name
            layer_dir.mkdir(exist_ok=True)
            for f in frames:
                rgba = preds[(name, f)][0]["full"][0].view(np.uint8).reshape(C, C, 4)
                Image.fromarray(rgba, "RGBA").save(layer_dir / f"{name}_{f:03d}.png")

        def frame_rgb(f, pick):
            return composite([(pick(name), ms["cels"][(name, f)][1], ms["cels"][(name, f)][2])
                              for name in layers if (name, f) in ms["cels"]])
        written = 0
        for gi, (tag, gframes) in enumerate(groups):
            rows = {"base": [frame_rgb(f, lambda n, f=f: cel(ms, n, f)) for f in gframes]}
            for stage in STAGES:
                rows[stage] = [frame_rgb(f, lambda n, f=f, s=stage: preds[(n, f)][0][s][0]) for f in gframes]
            rows["flags"] = [with_flags(rows["full"][i], np.any([preds[(n, f)][1] for n in layers], 0))
                             for i, f in enumerate(gframes)]
            ink = np.any([np.any(np.abs(r - BG) > 0, 2) for v in rows.values() for r in v], 0)
            if not ink.any():
                continue
            ys, xs = np.nonzero(ink)
            box = (max(ys.min() - 4, 0), min(ys.max() + 5, C), max(xs.min() - 4, 0), min(xs.max() + 5, C))
            stem = f"{gi:02d}_{tag.replace(' ', '_')}"
            render(out / "gifs" / f"{stem}.gif", out / "ablation" / f"{stem}.png", gframes, rows, box, ms["durations"])
            written += 1
        print(f"   wrote {written} animations to {out / 'gifs'} (empty ones skipped)")
        total = sum(np.count_nonzero(preds[(n, f)][0]["full"][0]) for n in layers for f in frames)
        flagged = sum(np.count_nonzero(preds[(n, f)][1]) for n in layers for f in frames)
        print(f"   flagged {flagged / max(total, 1) * 100:.0f}% of predicted pixels; wrote {out}")

        if round1:
            print("   vs your painted template frames:")
            print("    round 1 (learned from the skin-test pose only):")
            score_rows(round1)
            print("    round 2 (each frame predicted after also learning your other painted frames):")
            results = []
            for n, extra in painted.items():
                for i, (b, s) in enumerate(extra):
                    pairs = [(cel(st, n, 0), cel(st, n, k))] + extra[:i] + extra[i + 1:]
                    p, fl, _ = LayerModel(pairs, use_forest).predict(b)
                    results.append((p, fl, s))
            score_rows(results)

    for p in inputs:
        assert sha256(p) == before[p], f"{p} changed during the run"
    print(f"\ninputs unchanged (sha256 checked): {', '.join(p.name for p in inputs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
