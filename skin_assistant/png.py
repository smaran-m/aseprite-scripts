from __future__ import annotations

from dataclasses import dataclass
import struct
import zlib
from pathlib import Path


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class RGBAImage:
    width: int
    height: int
    pixels: bytes

    def __post_init__(self) -> None:
        expected = self.width * self.height * 4
        if self.width < 1 or self.height < 1 or len(self.pixels) != expected:
            raise ValueError(f"invalid RGBA image: expected {expected} bytes")

    def pixel(self, x: int, y: int) -> tuple[int, int, int, int]:
        offset = (y * self.width + x) * 4
        return tuple(self.pixels[offset : offset + 4])  # type: ignore[return-value]


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    return a if pa <= pb and pa <= pc else b if pb <= pc else c


def read_png(path: str | Path) -> RGBAImage:
    data = Path(path).read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError(f"not a PNG file: {path}")

    position = len(PNG_SIGNATURE)
    width = height = bit_depth = color_type = interlace = None
    palette: list[tuple[int, int, int]] = []
    transparency = b""
    compressed = bytearray()
    while position < len(data):
        if position + 12 > len(data):
            raise ValueError("truncated PNG chunk")
        length = struct.unpack(">I", data[position : position + 4])[0]
        kind = data[position + 4 : position + 8]
        payload = data[position + 8 : position + 8 + length]
        crc = data[position + 8 + length : position + 12 + length]
        if len(payload) != length or len(crc) != 4:
            raise ValueError("truncated PNG payload")
        expected_crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
        if struct.unpack(">I", crc)[0] != expected_crc:
            raise ValueError("PNG CRC mismatch")
        position += 12 + length

        if kind == b"IHDR":
            width, height, bit_depth, color_type, compression, filtering, interlace = struct.unpack(
                ">IIBBBBB", payload
            )
            if compression != 0 or filtering != 0:
                raise ValueError("unsupported PNG compression/filter method")
        elif kind == b"PLTE":
            if len(payload) % 3:
                raise ValueError("invalid PNG palette")
            palette = [tuple(payload[i : i + 3]) for i in range(0, len(payload), 3)]  # type: ignore[list-item]
        elif kind == b"tRNS":
            transparency = payload
        elif kind == b"IDAT":
            compressed.extend(payload)
        elif kind == b"IEND":
            break

    if None in (width, height, bit_depth, color_type, interlace):
        raise ValueError("missing PNG header")
    if bit_depth != 8 or interlace != 0:
        raise ValueError("only non-interlaced 8-bit PNGs are supported")
    channels_by_type = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if color_type not in channels_by_type:
        raise ValueError(f"unsupported PNG color type {color_type}")
    channels = channels_by_type[color_type]
    stride = width * channels
    raw = zlib.decompress(bytes(compressed))
    if len(raw) != height * (stride + 1):
        raise ValueError("unexpected PNG scanline size")

    rows: list[bytearray] = []
    cursor = 0
    for _ in range(height):
        filter_type = raw[cursor]
        cursor += 1
        scanline = bytearray(raw[cursor : cursor + stride])
        cursor += stride
        previous = rows[-1] if rows else bytearray(stride)
        for i in range(stride):
            left = scanline[i - channels] if i >= channels else 0
            above = previous[i]
            upper_left = previous[i - channels] if i >= channels else 0
            if filter_type == 1:
                scanline[i] = (scanline[i] + left) & 0xFF
            elif filter_type == 2:
                scanline[i] = (scanline[i] + above) & 0xFF
            elif filter_type == 3:
                scanline[i] = (scanline[i] + ((left + above) // 2)) & 0xFF
            elif filter_type == 4:
                scanline[i] = (scanline[i] + _paeth(left, above, upper_left)) & 0xFF
            elif filter_type != 0:
                raise ValueError(f"unsupported PNG filter {filter_type}")
        rows.append(scanline)

    rgba = bytearray(width * height * 4)
    out = 0
    for row in rows:
        for x in range(width):
            i = x * channels
            if color_type == 6:
                values = row[i : i + 4]
            elif color_type == 2:
                values = row[i : i + 3] + b"\xff"
            elif color_type == 3:
                index = row[i]
                if index >= len(palette):
                    raise ValueError("palette index outside PLTE")
                alpha = transparency[index] if index < len(transparency) else 255
                values = bytes((*palette[index], alpha))
            elif color_type == 4:
                values = bytes((row[i], row[i], row[i], row[i + 1]))
            else:
                values = bytes((row[i], row[i], row[i], 255))
            rgba[out : out + 4] = values
            out += 4
    return RGBAImage(width, height, bytes(rgba))


def _chunk(kind: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    )


def encode_png(image: RGBAImage) -> bytes:
    rows = bytearray()
    stride = image.width * 4
    for y in range(image.height):
        rows.append(0)
        rows.extend(image.pixels[y * stride : (y + 1) * stride])
    header = struct.pack(">IIBBBBB", image.width, image.height, 8, 6, 0, 0, 0)
    return PNG_SIGNATURE + _chunk(b"IHDR", header) + _chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + _chunk(b"IEND", b"")
