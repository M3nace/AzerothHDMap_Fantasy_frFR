"""Replace the English place names painted into a Fantasy-style map with French ones.

OCR finds the labels, LaMa erases them, then the French names are lettered in IM Fell
English SC (small caps, like the originals) in a darker shade of the label's own ink."""
import sys, os, json
import numpy as np, cv2, onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from rapidocr_onnxruntime import RapidOCR

M = os.environ.get("AHD_MODELS", "H:/Claude/tools/models/")   # lama_fp32.onnx + fonts/
MAP_SIZE = (4008, 2672)
lama = ort.InferenceSession(M + "lama_fp32.onnx", providers=["CPUExecutionProvider"])  # DirectML fails on this LaMa export
ocr = RapidOCR()

def find_labels(im):
    """OCR at half size (labels are big), boxes back in full-size pixels."""
    small = np.array(im.resize((im.width // 2, im.height // 2)))
    res, _ = ocr(small)
    out = []
    for box, txt, conf in res or []:
        xs = [p[0] * 2 for p in box]; ys = [p[1] * 2 for p in box]
        out.append({"text": txt, "conf": conf, "box": [min(xs), min(ys), max(xs), max(ys)]})
    return out

def text_mask(arr, box, pad):
    """Dark ink strokes inside the box, grown a little, plus the light glow painted around them."""
    x0, y0, x1, y1 = [int(v) for v in box]
    h, w = arr.shape[:2]
    px = pad + (y1 - y0)                 # OCR boxes often clip the first and last letters
    x0, y0, x1, y1 = max(0, x0 - px), max(0, y0 - pad), min(w, x1 + px), min(h, y1 + pad)
    g = cv2.cvtColor(arr[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = max(31, ((y1 - y0) // 2) | 1)
    bg = cv2.medianBlur(g.astype(np.uint8), min(k, 255)).astype(np.float32)
    ink = ((bg - g) > 18).astype(np.uint8) * 255
    ink = cv2.dilate(ink, np.ones((7, 7), np.uint8), iterations=2)
    # glow: noticeably lighter than the surrounding art, close to the ink
    wide = cv2.blur(g, (k * 3 | 1, k * 3 | 1))
    glow = ((g - wide) > 10).astype(np.uint8) * 255
    near_ink = cv2.dilate(ink, np.ones((int((y1 - y0) * 0.5) | 1,) * 2, np.uint8))
    m = ink | (glow & near_ink)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    full = np.zeros((h, w), np.uint8); full[y0:y1, x0:x1] = m
    return full

def _lama(arr, mask, ax, ay, s):
    h, w = arr.shape[:2]
    crop = arr[ay:ay + s, ax:ax + s].copy(); mc = mask[ay:ay + s, ax:ax + s]
    img = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    mk = (cv2.resize(mc, (512, 512), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
    out = lama.run(None, {"image": img.transpose(2, 0, 1)[None], "mask": mk[None, None]})[0][0]
    out = out.transpose(1, 2, 0)
    if out.max() <= 1.5: out = out * 255
    out = cv2.resize(np.clip(out, 0, 255).astype(np.uint8), (s, s), interpolation=cv2.INTER_CUBIC)
    a = cv2.GaussianBlur(mc.astype(np.float32) / 255, (9, 9), 0)[..., None]
    arr[ay:ay + s, ax:ax + s] = (out * a + crop * (1 - a)).astype(np.uint8)

def inpaint(arr, mask, box):
    """LaMa in square windows a few letters wide, walking along the label, so big labels keep detail.
    Each window fills what it covers; the next one sees that as context."""
    h, w = arr.shape[:2]
    mask = mask.copy()
    x0, y0, x1, y1 = box
    lh = y1 - y0
    s = int(min(max(lh * 3.2, 320), min(w, h)))
    ys, xs = np.nonzero(mask)
    if not len(xs): return
    mx0, mx1, my0, my1 = xs.min(), xs.max(), ys.min(), ys.max()
    step = int(s * 0.55)
    rows = range(int(my0), int(my1) + 1, step) if my1 - my0 > s * 0.6 else [int((my0 + my1) / 2)]
    for cy in rows:
        for cx in range(int(mx0) + s // 3, int(mx1) + step, step):
            ax = int(min(max(cx - s / 2, 0), w - s)); ay = int(min(max(cy - s / 2, 0), h - s))
            sub = mask[ay:ay + s, ax:ax + s]
            if not sub.any(): continue
            _lama(arr, mask, ax, ay, s)
            # mark the window's middle as done
            m0 = s // 6
            mask[ay + m0: ay + s - m0, ax + m0: ax + s - m0] = 0
    if mask.any():   # leftovers at the edges
        ys, xs = np.nonzero(mask)
        for cx, cy in zip(xs[:: max(1, len(xs) // 8)], ys[:: max(1, len(ys) // 8)]):
            if not mask[cy, cx]: continue
            ax = int(min(max(cx - s / 2, 0), w - s)); ay = int(min(max(cy - s / 2, 0), h - s))
            _lama(arr, mask, ax, ay, s); mask[ay:ay + s, ax:ax + s] = 0

def ink_colour(arr, mask):
    px = arr[mask > 0].reshape(-1, 3)
    lum = px.mean(1)
    return tuple(int(v) for v in np.median(px[lum < np.percentile(lum, 25)], 0))

def letter(im, text, box, colour, font_path=M + "fonts/CormorantSC-SemiBold.ttf", variation=None, scale=1.25):
    """Draw text centred on the box, same cap height, lines split by '|'.
    The ink is multiplied into the art, slightly softened, so the parchment shows through like paint."""
    x0, y0, x1, y1 = box
    ox0, oy0, ox1, oy1 = box                        # where the English label was
    lines = text.split("|")
    line_h = (y1 - y0) / len(lines)
    size = int(line_h * scale)
    d = ImageDraw.Draw(im)
    def font(sz):
        f = ImageFont.truetype(font_path, sz)
        if variation:
            try: f.set_variation_by_name(variation)
            except Exception: pass
        return f
    f = font(size)
    maxw = max(x1 - x0, 1) * 1.08      # stay about as wide as the English label, off the details
    target = size
    while max(d.textlength(l, font=f) for l in lines) > maxw and size > 10:
        size -= 1; f = font(size)
    if len(lines) == 1 and size < target * 0.8 and " " in text:
        sp = [i for i, c in enumerate(text) if c == " "]
        mid = min(sp, key=lambda i: abs(i - len(text) / 2))
        lines = [text[:mid], text[mid + 1:]]
        size = target; f = font(size)
        while max(d.textlength(l, font=f) for l in lines) > maxw and size > 10:
            size -= 1; f = font(size)
        line_h = size * 0.95
        y0, y1 = (y0 + y1) / 2 - line_h, (y0 + y1) / 2 + line_h
    # never much smaller than the English label: a long single word (Tranchecolline for Razor
    # Hill) may run a bit wider instead of shrinking to an unreadable size
    if size < target * 0.8:
        size = int(target * 0.8); f = font(size)
    # keep the text inside the map's frame (the art is 4008x2672 on a 4096x3072 canvas)
    W, H = MAP_SIZE; tw = max(d.textlength(l, font=f) for l in lines)
    # The text may reach as close to the frame as the English label did (banners sit right on
    # it), but no closer than that or a safe margin, whichever is nearer the edge.
    left, right = min(ox0, W * 0.055), max(ox1, W * 0.945)
    top, bottom = min(oy0, H * 0.065), max(oy1, H * 0.935)
    cx = min(max((x0 + x1) / 2, left + tw / 2), right - tw / 2)
    th = line_h * len(lines) + (size * 0.3 if len(lines) > 1 else 0)   # + accents when wrapped
    ymid = min(max((y0 + y1) / 2, top + th / 2), bottom - th / 2)
    y0, y1 = ymid - (y1 - y0) / 2, ymid + (y1 - y0) / 2
    mask = Image.new("L", im.size, 0); md = ImageDraw.Draw(mask)
    cy = (y0 + y1) / 2 - line_h * (len(lines) - 1) / 2
    for i, l in enumerate(lines):
        md.text((cx, cy + i * line_h), l, font=f, fill=255, anchor="mm")
    # soft parchment glow behind the letters, like the original labels have
    glow = mask.filter(ImageFilter.MaxFilter(max(3, (size // 6) | 1))).filter(ImageFilter.GaussianBlur(max(2, size / 7)))
    arr = np.asarray(im.convert("RGB")).astype(np.float32)
    ga = np.asarray(glow).astype(np.float32)[..., None] / 255 * 0.6
    arr = arr * (1 - ga) + np.array((238, 222, 178), np.float32) * ga
    mask = mask.filter(ImageFilter.GaussianBlur(0.7))
    a = np.asarray(mask).astype(np.float32)[..., None] / 255 * 0.97
    ink = np.array(colour, np.float32) * 0.6       # darker than the old ink, for contrast
    out = arr * (1 - a) + (arr * ink / 255 * 0.3 + ink * 0.7) * a
    im.paste(Image.fromarray(out.clip(0, 255).astype(np.uint8)))

def relabel(im, names, report=None, font=None):
    """names: OCR text (upper, no spaces) -> French text, '|' for line breaks.
    A French text starting with '+' is merged into the previous label's box (second line)."""
    arr = np.array(im.convert("RGB"))
    labels = find_labels(im)
    key = lambda t: "".join(c for c in t.upper() if c.isalnum())
    todo, i = [], 0
    for lab in labels:
        fr = names.get(key(lab["text"]))
        if fr is None:
            if report is not None: report.append(lab["text"])
            continue
        if fr == "+" and todo:            # continuation line of the previous label
            b = todo[-1]["box"]; nb = lab["box"]
            todo[-1]["box"] = [min(b[0], nb[0]), min(b[1], nb[1]), max(b[2], nb[2]), max(b[3], nb[3])]
            todo[-1]["masks"].append(lab["box"]); continue
        todo.append({"fr": fr, "box": lab["box"], "masks": [lab["box"]]})
    for t in todo:
        m = np.zeros(arr.shape[:2], np.uint8)
        pad = int((t["box"][3] - t["box"][1]) * 0.15) + 6
        for b in t["masks"]: m |= text_mask(arr, b, pad)
        t["colour"] = ink_colour(arr, m)
        inpaint(arr, m, t["box"])
    out = Image.fromarray(arr)
    for t in todo: letter(out, t["fr"], t["box"], t["colour"], **(font or {}))
    return out, labels, todo
