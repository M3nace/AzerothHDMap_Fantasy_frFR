"""Group OCR lines into labels and find each label's French name."""
import difflib
from names import norm

def near(a, b):
    """b sits right under a (multi-line label)."""
    ax0, ay0, ax1, ay1 = a; bx0, by0, bx1, by1 = b
    h = ay1 - ay0
    return -h * 0.4 <= by0 - ay1 < max(h, by1 - by0) * 0.9 and abs((ax0 + ax1) / 2 - (bx0 + bx1) / 2) < max(ax1 - ax0, bx1 - bx0) * 0.6 \
        and 0.5 < (by1 - by0) / h < 3

def lookup(text, d, cutoff=0.86):
    k = norm(text)
    if k in d: return d[k], k
    if k.startswith("THE") and k[3:] in d: return d[k[3:]], k[3:]
    m = difflib.get_close_matches(k, list(d), n=1, cutoff=cutoff)
    return (d[m[0]], m[0]) if m else (None, None)

def join_lines(labels):
    """OCR often returns each spaced-out word on its own: join words on the same line."""
    labs = sorted(labels, key=lambda l: l["box"][0]); out = []
    for l in labs:
        x0, y0, x1, y1 = l["box"]; h = y1 - y0
        for o in out:
            ox0, oy0, ox1, oy1 = o["box"]; oh = oy1 - oy0
            if abs((y0 + y1) - (oy0 + oy1)) / 2 < min(h, oh) * 0.45 and 0.6 < h / oh < 1.6 and -h < x0 - ox1 < max(h, oh) * 2.2:
                o["text"] += " " + l["text"]; o["box"] = [ox0, min(y0, oy0), max(x1, ox1), max(y1, oy1)]
                o["parts"].append(l["box"]); break
        else:
            out.append({"text": l["text"], "box": list(l["box"]), "parts": [l["box"]]})
    return out

def match(labels, d):
    """Returns [{'fr', 'en', 'lines':[boxes], 'box'}] and the unmatched OCR texts."""
    # drop OCR noise from icons: keep Latin text of 3+ letters
    labels = [l for l in labels if sum(c.isascii() and c.isalpha() for c in l["text"]) >= 3
              and all(c.isascii() or not c.isalpha() for c in l["text"])]
    labs = sorted(join_lines(labels), key=lambda l: (l["box"][1], l["box"][0]))
    used, out, miss = set(), [], []
    for i, l in enumerate(labs):
        if i in used: continue
        group = [i]
        # try to extend downward with up to 2 more lines when the joined text is a known name
        best = lookup(l["text"], d) if len(norm(l["text"])) > 2 else (None, None)
        best_group = [i] if best[0] else None
        cur = i
        for _ in range(2):
            nxt = [j for j in range(len(labs)) if j not in used and j not in group and near(labs[cur]["box"], labs[j]["box"])]
            if not nxt: break
            group.append(nxt[0]); cur = nxt[0]
            txt = " ".join(labs[g]["text"] for g in group)
            r = lookup(txt, d)
            if r[0]: best, best_group = r, list(group)
        if not best_group:
            miss.append(l["text"]); continue
        used.update(best_group)
        boxes = [labs[g]["box"] for g in best_group]
        out.append({"fr": best[0], "en": " ".join(labs[g]["text"] for g in best_group), "lines": boxes,
                    "box": [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]})
    # stray articles ("THE", "OF") left over: erase them with the label they belong to
    rest = []
    for l in labs:
        if l["text"] in miss and norm(l["text"]) in ("THE", "OF", "LE", "LA") and out:
            x0, y0, x1, y1 = l["box"]; cx = (x0 + x1) / 2
            cand = [t for t in out if t["box"][0] - (y1 - y0) < cx < t["box"][2] + (y1 - y0)
                    and -2 * (y1 - y0) < t["box"][1] - y1 < 3 * (y1 - y0)]
            if cand:
                cand.sort(key=lambda t: abs(t["box"][1] - y1) + abs((t["box"][0] + t["box"][2]) / 2 - cx))
                cand[0].setdefault("extra", []).append(l["box"]); miss.remove(l["text"]); continue
    return out, miss
