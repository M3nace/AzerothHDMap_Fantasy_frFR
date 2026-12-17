import sys, json, os, difflib
sys.path.insert(0, os.path.dirname(__file__))
from PIL import Image
import relabel as R, names as N
A = os.environ.get("AHD_FANTASY", "H:/World of Warcraft/_forever_/Interface/AddOns/AzerothHDMap_Fantasy/Packs/fantasy/")
S = sys.argv[1]
keys = sorted({f.rsplit("_1_", 1)[0] for f in os.listdir(A)})
out = {}
for k in keys:
    im = Image.new("RGB", (4096, 3072))
    for n in range(12): im.paste(Image.open(A + f"{k}_1_{n+1}.blp").convert("RGB"), ((n % 4) * 1024, (n // 4) * 1024))
    im.save(f"{S}/fantasy/src/{k}.png")
    out[k] = R.find_labels(im)
    print(k, len(out[k]), flush=True)
json.dump(out, open(f"{S}/fantasy/labels.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
