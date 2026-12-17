"""Relabel every Fantasy map in French. Writes full-size PNGs and half-size previews."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
import relabel as R, names as N, match as M

# --letter-only: reuse the erased maps of an earlier run (fantasy/erased/), only redo the lettering
letter_only = "--letter-only" in sys.argv
args = [a for a in sys.argv[1:] if a != "--letter-only"]
S = args[0]; only = set(args[1].split(",")) if len(args) > 1 else None
H = os.path.dirname(os.path.abspath(__file__))
d = N.load(S + "/enUS/names_enUS.json", S + "/frFR/names_frFR.json", json.load(open(H + "/overrides.json", encoding="utf-8")))
labels = json.load(open(S + "/fantasy/labels.json", encoding="utf-8"))
MANUAL = json.load(open(H + "/manual.json", encoding="utf-8"))
FONT = dict(font_path=R.M + "fonts/IMFeENsc28P.ttf", scale=1.2)
os.makedirs(S + "/fantasy/erased", exist_ok=True); os.makedirs(S + "/fantasy/fr", exist_ok=True); os.makedirs(S + "/fantasy/preview", exist_ok=True)
report = {}
for k, L in labels.items():
    if only and k not in only: continue
    im = Image.open(f"{S}/fantasy/src/{k}.png").convert("RGB")
    arr = np.array(im)
    found, miss = M.match(L, d)
    man = MANUAL.get(k, {})
    def inter(a, b): return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])
    for e in man.get("labels", []):
        found = [t for t in found if not inter(t["box"], e["box"])]
        found.append({"fr": e["fr"], "en": "(manual)", "lines": [e["box"]], "box": e["box"]})
    for pre in man.get("above", []):
        for t in found:
            if t["en"].upper().startswith(pre):
                x0, y0, x1, y1 = t["lines"][0]; h = y1 - y0; cx = (x0 + x1) / 2
                t.setdefault("extra", []).append([cx - h * 1.6, y0 - h * 1.1, cx + h * 1.6, y0 + h * 0.1])
    cache = f"{S}/fantasy/erased/{k}"
    if letter_only and os.path.exists(cache + ".png"):
        arr = np.array(Image.open(cache + ".png").convert("RGB"))
        colours = json.load(open(cache + ".json", encoding="utf-8"))
        for i, t in enumerate(found): t["colour"] = tuple(colours[i])
    else:
        for t in found:
            m = np.zeros(arr.shape[:2], np.uint8)
            pad = int((t["lines"][0][3] - t["lines"][0][1]) * 0.15) + 6
            for b in t["lines"] + t.get("extra", []): m |= R.text_mask(arr, b, pad)
            t["colour"] = R.ink_colour(arr, m)
            R.inpaint(arr, m, t["box"])
        Image.fromarray(arr).save(cache + ".png")
        json.dump([list(t["colour"]) for t in found], open(cache + ".json", "w"))
    out = Image.fromarray(arr)
    # "shift": [[English label start, dx, dy]] moves the French text only (after erasing), for a
    # name that runs into something when centred on the English label
    for pre, dx, dy in man.get("shift", []):
        for t in found:
            if t["en"].upper().startswith(pre):
                x0, y0, x1, y1 = t["box"]; t["box"] = [x0 + dx, y0 + dy, x1 + dx, y1 + dy]
    for t in found:
        h = (t["lines"][0][3] - t["lines"][0][1])
        # big region names in small caps (like the original), small place names in capitals
        txt = t["fr"] if h > 75 else t["fr"].upper()
        if len(t["lines"]) > 1 and len(txt) > 14 and "|" not in txt and " " in txt:
            sp = [i for i, c in enumerate(txt) if c == " "]; mid = min(sp, key=lambda i: abs(i - len(txt) / 2))
            txt = txt[:mid] + "|" + txt[mid + 1:]
        if not txt: continue
        box = t["box"]
        if len(t["lines"]) > 1 and "|" not in txt:   # one word now, where the English took two lines:
            cy = (box[1] + box[3]) / 2                  # letter it at one line's height, not two
            box = [box[0], cy - h / 2, box[2], cy + h / 2]
        R.letter(out, txt, box, t["colour"], **FONT)
    out.save(f"{S}/fantasy/fr/{k}.png")
    out.crop((0, 0, 4008, 2672)).resize((1336, 891), Image.LANCZOS).save(f"{S}/fantasy/preview/{k}.jpg", quality=85)
    report[k] = {"ok": [(t["en"], t["fr"]) for t in found], "miss": miss}
    print(k, len(found), "ok,", len(miss), "missed", flush=True)
json.dump(report, open(S + "/fantasy/report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
