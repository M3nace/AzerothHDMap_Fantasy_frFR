"""English -> French place names, from the client's own tables (AreaTable, UiMap) in both languages."""
import json, re, unicodedata

def norm(t):
    t = unicodedata.normalize("NFKD", t.upper())
    return "".join(c for c in t if c.isalnum())

def clean_fr(t):
    t = re.sub(r"\s*\([^)]*\)\s*$", "", t)          # "Marche de l'Ouest (Westfall)" -> "Marche de l'Ouest"
    return t.replace("\u2019", "'").strip()

def load(en_path, fr_path, overrides=None):
    en = json.load(open(en_path, encoding="utf-8")); fr = json.load(open(fr_path, encoding="utf-8"))
    d = {}
    for kind in ("area", "uiMap"):
        for k, e in en[kind].items():
            f = fr[kind].get(k)
            if e and f:
                d.setdefault(norm(e), clean_fr(f))
                # "Stormwind City" is labelled "Stormwind"; "The X" often loses its article
                for suffix in (" City",):
                    if e.endswith(suffix): d.setdefault(norm(e[: -len(suffix)]), clean_fr(f))
                if e.startswith("The "): d.setdefault(norm(e[4:]), clean_fr(f))
    for k, v in (overrides or {}).items(): d[norm(k)] = v
    return d
