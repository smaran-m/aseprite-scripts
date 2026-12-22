from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path

import numpy as np

from .skintest_bakeoff import C, animation_groups, cel, read_aseprite, sha256, suggest_frames

DESCRIPTION = "Write an Aseprite skin template from the frames least like the skin-test pose."

SRC = Path("test_assets/updated_source")


def chunk(kind: int, data: bytes) -> bytes:
    return struct.pack("<IH", len(data) + 6, kind) + data


def string(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<H", len(b)) + b


def write_aseprite(path: Path, layers, frames, palette=(), duration=200):
    out = []
    for i, (_, cels) in enumerate(frames):
        chunks = []
        if i == 0:
            chunks.append(chunk(0x2007, struct.pack("<HHI8x", 1, 0, 0)))
            if palette:
                chunks.append(chunk(0x2019, struct.pack("<III8x", len(palette), 0, len(palette) - 1)
                                    + b"".join(struct.pack("<H4B", 0, *c) for c in palette)))
            for name, level, group, flags in layers:
                chunks.append(chunk(0x2004, struct.pack("<HHHHHHB3x", flags, int(group), level, 0, 0, 0, 255)
                                    + string(name)))
            chunks.append(chunk(0x2018, struct.pack("<H8x", len(frames)) + b"".join(
                struct.pack("<HHBH6x3Bx", j, j, 0, 0, 0, 0, 0) + string(tag) for j, (tag, _) in enumerate(frames))))
        for li, img in cels.items():
            ys, xs = np.nonzero(img)
            if not len(ys):
                continue
            y0, x0 = int(ys.min()), int(xs.min())
            crop = np.ascontiguousarray(img[y0:ys.max() + 1, x0:xs.max() + 1])
            chunks.append(chunk(0x2005, struct.pack("<HhhBHh5xHH", li, x0, y0, 255, 2, 0, crop.shape[1], crop.shape[0])
                                + zlib.compress(crop.tobytes())))
        body = b"".join(chunks)
        out.append(struct.pack("<IHHHxxI", 16 + len(body), 0xF1FA, min(len(chunks), 0xFFFF), duration, len(chunks)) + body)
    body = b"".join(out)
    header = struct.pack("<IHHHHHIHIIB3xHBBhhHH84x", 128 + len(body), 0xA5E0, len(frames), C, C, 32, 1, 100, 0, 0,
                         0, len(palette), 1, 1, 0, 0, 16, 16)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + body)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--skintest", type=Path, default=SRC / "knight-skintest.aseprite")
    parser.add_argument("--masters", type=Path, nargs="+",
                        default=[SRC / f"knight_base_{m}.aseprite" for m in ("sword", "staff", "fists")])
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("test_assets/skin_work/template/knight-skin-template.aseprite"))
    args = parser.parse_args(argv)

    inputs = [args.skintest, *args.masters]
    before = {p: sha256(p) for p in inputs}
    st = read_aseprite(args.skintest)
    sprites = {p: read_aseprite(p) for p in args.masters}
    layers = [n for n in st["layers"] if (n, 0) in st["cels"] and all(n in s["layers"] for s in sprites.values())]
    cands, labels = [], []
    for p, s in sprites.items():
        for tag, fs in animation_groups(s, "all"):
            if tag != "untagged":
                cands += [(s, f) for f in fs]
                labels += [f"{p.stem.rsplit('_', 1)[-1]} {f} {tag}" for f in fs]
    print(f"{len(cands)} tagged frames in {len(sprites)} movesets; layers: {', '.join(layers)}")
    picks = suggest_frames(st, cands, layers, args.frames)

    empty = np.zeros((C, C), np.uint32)
    spec = ([("base", 0, True, 1)] + [(n, 1, False, 1) for n in layers]
            + [("skin", 0, True, 3)] + [(n, 1, False, 3) for n in layers])
    frames = []
    for i in picks:
        s, f = cands[i]
        frames.append((labels[i], {1 + j: empty if n in s["hidden"] else cel(s, n, f) for j, n in enumerate(layers)}))
        print(f"   frame {len(frames)}: {labels[i]}")
    used = np.unique(np.concatenate([img.ravel() for img, _, _ in st["cels"].values()]))
    palette = [tuple(np.array([c], np.uint32).view(np.uint8)) for c in used[used != 0][:256]]
    write_aseprite(args.out, spec, frames, palette)

    back = read_aseprite(args.out)
    assert [t for t, _, _ in back["tags"]] == [t for t, _ in frames] and not back["hidden"]
    for k, (_, cels) in enumerate(frames):
        for j, n in enumerate(layers):
            assert np.array_equal(cel(back, f"base/{n}", k), cels[1 + j]), (k, n)
            assert not cel(back, f"skin/{n}", k).any()
    for p in inputs:
        assert sha256(p) == before[p], f"{p} changed during the run"
    print(f"wrote {args.out} (read back and checked; inputs unchanged)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
