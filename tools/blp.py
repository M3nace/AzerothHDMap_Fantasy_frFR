"""BLP2 DXT1 writer (same as the French HD pack's tools/build_pack.py)."""
import argparse
import io
import os
import struct
import sys

from PIL import Image

STYLE = "HD_FR"


def dxt1(img):
    """BC1-compress an RGB image with Pillow, return the raw block data."""
    buf = io.BytesIO()
    img.save(buf, "DDS", pixel_format="DXT1")
    return buf.getvalue()[128:]          # skip the DDS header


def write_blp(path, img):
    """BLP2, encoding 2 (DXT), no alpha, DXT1, full mip chain (what the game expects)."""
    img = img.convert("RGB")
    w, h = img.size
    mips = []
    level = img
    while True:
        lw, lh = level.size
        if lw < 4 or lh < 4:                     # smallest DXT block
            pad = Image.new("RGB", (max(lw, 4), max(lh, 4)))
            pad.paste(level, (0, 0))
            mips.append(dxt1(pad))
        else:
            mips.append(dxt1(level))
        if lw == 1 and lh == 1 or len(mips) == 16:
            break
        level = level.resize((max(1, lw // 2), max(1, lh // 2)), Image.LANCZOS)
    header_size = 148 + 256 * 4                  # header + (unused) palette
    offsets, sizes, pos = [], [], header_size
    for m in mips:
        offsets.append(pos)
        sizes.append(len(m))
        pos += len(m)
    offsets += [0] * (16 - len(offsets))
    sizes += [0] * (16 - len(sizes))
    with open(path, "wb") as f:
        f.write(b"BLP2")
        f.write(struct.pack("<I", 1))            # type 1 = DirectX
        f.write(struct.pack("<BBBB", 2, 0, 0, 1))  # encoding DXT, alpha 0, format DXT1, has mips
        f.write(struct.pack("<II", w, h))
        f.write(struct.pack("<16I", *offsets))
        f.write(struct.pack("<16I", *sizes))
        f.write(b"\0" * 1024)
        for m in mips:
            f.write(m)


