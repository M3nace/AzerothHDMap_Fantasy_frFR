"""Unexplored ("hidden fog") art for the Fantasy style: the parts of each map that Blizzard
reveals with exploration overlays become blank grained parchment, like the game's
own base map. Overlay areas = where the game's full map differs from its base map
(layer1_full.png / layer1_base.png from WoW Forever Map Extractor, in <work>/frFR/<uiMapID>/).
python unexplored.py <work> [key,key]   (reads fantasy/fr/<key>.png, writes fantasy/fr_u/<key>.png)"""
import sys, os, re, json
import numpy as np, cv2
from PIL import Image

S = sys.argv[1]; only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
keys = {}   # map slug -> uiMapID, from the core's Packs/MapKeys.lua (AHD_MAPKEYS)
for m in re.finditer(r'\[(\d+)\]="([^"]+)"', open(os.environ.get("AHD_MAPKEYS", "H:/Claude/upstream/azeroth-hd-map/Packs/MapKeys.lua"), encoding="utf-8").read()):
    keys.setdefault(m.group(2), m.group(1))
os.makedirs(f"{S}/fantasy/fr_u", exist_ok=True)
LABELS = json.load(open(f"{S}/fantasy/labels.json", encoding="utf-8"))
norm = lambda t: "".join(c for c in t.upper() if c.isalnum())
ZONES = {norm(n) for n in json.load(open(f"{S}/enUS/names_enUS.json", encoding="utf-8"))["uiMap"].values()}
ZONES |= {z[3:] for z in ZONES if z.startswith("THE")}

def keep_labels(m, raw, key):
    """Names of the land around the zone (neighbours, seas) sit outside the overlays: keep them."""
    keep = np.zeros_like(m)
    for l in LABELS.get(key, []):
        x0, y0, x1, y1 = [int(v) for v in l["box"]]
        h = y1 - y0; px = max(h, (x1 - x0) // 2)       # French names run longer than the English
        x0, y0, x1, y1 = max(0, x0 - px), max(0, y0 - h), min(4008, x1 + px), min(2672, y1 + h)
        zone = any(norm(w) in ZONES for w in [l["text"]] if len(norm(w)) > 4)
        if x1 > x0 and y1 > y0 and (zone or (raw[y0:y1, x0:x1] > 127).mean() < 0.4):
            keep[y0:y1, x0:x1] = 1
    keep = cv2.GaussianBlur(keep, (0, 0), 15)
    return m * (1 - np.clip(keep * 1.5, 0, 1))

def overlay_mask(mid):
    full = np.asarray(Image.open(f"{S}/frFR/{mid}/layer1_full.png").convert("RGB")).astype(np.int16)[:668, :1002]
    base = np.asarray(Image.open(f"{S}/frFR/{mid}/layer1_base.png").convert("RGB")).astype(np.int16)[:668, :1002]
    m = (np.abs(full - base).max(2) > 12).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    raw = cv2.resize(m, (4008, 2672), interpolation=cv2.INTER_LINEAR)
    m = cv2.dilate(raw, np.ones((17, 17), np.uint8))
    return raw, cv2.GaussianBlur(m, (0, 0), 6).astype(np.float32) / 255

def parchment(art, key, m):
    """Blank paper in the map's own paper colour, with crisp grain: fine speckle, short fibres
    and soft stains at several scales (procedural, so no repeating pattern)."""
    a = art.astype(np.float32)
    free = (m < 0.05)
    free[:200] = free[-200:] = False; free[:, :200] = free[:, -200:] = False
    lum = a.mean(2)
    paper = free & (lum > np.percentile(lum[free], 55)) & (a[..., 2] < a[..., 0])   # light, not sea
    colour = np.median(a[paper], 0) if paper.sum() > 1000 else np.array((226, 200, 150), np.float32)
    rng = np.random.default_rng(abs(hash(key)) % 2**32)
    def noise(sigma, shape=(2672, 4008), down=1):
        n = rng.normal(0, 1, (shape[0] // down, shape[1] // down)).astype(np.float32)
        if sigma: n = cv2.GaussianBlur(n, (0, 0), sigma)
        if down > 1: n = cv2.resize(n, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
        return n / (n.std() + 1e-6)
    speck = noise(0.6)
    fibre = cv2.GaussianBlur(rng.normal(0, 1, (2672, 4008)).astype(np.float32), (0, 0), sigmaX=2.5, sigmaY=1.4)
    fibre /= fibre.std() + 1e-6
    stain = noise(5, down=8) * 0.6 + noise(10, down=16) * 0.4
    shade = 1 + speck * 0.022 + fibre * 0.014 + stain * 0.045
    return colour * shade[..., None]

def frame_limit():
    """Keep the decorated frame out of the fog (inner edge about 125 px in)."""
    f = np.zeros((2672, 4008), np.float32); f[140:-140, 140:-140] = 1
    return cv2.GaussianBlur(f, (0, 0), 12)
FRAME = frame_limit()

for f in sorted(os.listdir(f"{S}/fantasy/fr")):
    key = os.path.splitext(f)[0]
    if not f.endswith(".png") or (only and key not in only): continue
    mid = key if key.isdigit() else keys.get(key)
    im = Image.open(f"{S}/fantasy/fr/{f}").convert("RGB"); canvas = np.asarray(im).copy()
    if mid and os.path.exists(f"{S}/frFR/{mid}/layer1_full.png"):
        art = canvas[:2672, :4008]
        raw, m = overlay_mask(mid)
        m = keep_labels(m * FRAME, raw, key)[..., None]
        out = art.astype(np.float32) * (1 - m) + parchment(art, key, m[..., 0]) * m
        canvas[:2672, :4008] = out.clip(0, 255).astype(np.uint8)
        note = f"{m.mean() * 100:.0f}% hidden"
    else:
        note = "no game map data: same as explored"
    Image.fromarray(canvas).save(f"{S}/fantasy/fr_u/{key}.png")
    Image.fromarray(canvas[:2672, :4008]).resize((1336, 891), Image.LANCZOS).save(f"{S}/fantasy/fr_u/{key}.jpg", quality=85)
    print(key, mid, note, flush=True)
