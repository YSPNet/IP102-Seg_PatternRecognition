import argparse
import collections
import json
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ip102seg_eval.common import ANNOTATIONS
from ip102seg_eval.semantic import render_label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--ann-dir", default=ANNOTATIONS)
    a = ap.parse_args()
    for sp in a.splits:
        d = json.load(open(os.path.join(a.ann_dir, f"{sp}.json")))
        by = collections.defaultdict(list)
        for x in d["annotations"]:
            by[x["image_id"]].append(x)
        os.makedirs(os.path.join(a.out_dir, "ann", sp), exist_ok=True)
        os.makedirs(os.path.join(a.out_dir, "splits"), exist_ok=True)
        stems = []
        for im in d["images"]:
            s = os.path.splitext(im["file_name"])[0]
            out = os.path.join(a.out_dir, "ann", sp, s + ".png")
            tmp = out + ".tmp.png"
            Image.fromarray(render_label(im, by[im["id"]])).save(tmp)
            os.replace(tmp, out)
            if sp != "train" or by[im["id"]]:
                stems.append(s)
        with open(os.path.join(a.out_dir, "splits", f"{sp}.txt"), "w") as f:
            f.write("\n".join(sorted(stems)) + "\n")
        print(sp, len(d["images"]), "label maps,", len(stems), "listed")


if __name__ == "__main__":
    main()
