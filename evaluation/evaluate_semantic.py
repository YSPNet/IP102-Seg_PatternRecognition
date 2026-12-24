import argparse
import collections
import json
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ip102seg_eval import semantic
from ip102seg_eval.common import ANNOTATIONS, read_predictions, write_json


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pred-dir")
    src.add_argument("--pred")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ann-dir", default=ANNOTATIONS)
    ap.add_argument("--score-thr", type=float, default=0.5)
    a = ap.parse_args()
    t0 = time.time()
    test = json.load(open(os.path.join(a.ann_dir, "test.json")))
    dd = json.load(open(os.path.join(a.ann_dir, "test_dedup.json")))
    K = 1 + max(c["id"] for c in test["categories"])
    assert K < 255, K
    stem = lambda im: os.path.splitext(im["file_name"])[0]
    imgs = {stem(im): im for im in test["images"]}
    anns = collections.defaultdict(list)
    for x in test["annotations"]:
        anns[x["image_id"]].append(x)
    stems = sorted(imgs)
    dedup = {stem(im) for im in dd["images"]}
    crops = collections.defaultdict(list)
    for c in dd["categories"]:
        crops[c["supercategory"]].append(c["id"]); crops[c["crop_group"]].append(c["id"])
    get_gt = lambda s: semantic.render_label(imgs[s], anns[imgs[s]["id"]])
    if a.pred_dir:
        def get_pred(s, shape):
            p = os.path.join(a.pred_dir, s + ".png")
            return np.array(Image.open(p)) if os.path.exists(p) else None
    else:
        kind, res = read_predictions(a.pred)
        assert kind == "mmdet", "--pred takes MMDetection predictions (results.pkl)"
        by = {os.path.splitext(os.path.basename(x["img_path"]))[0]: x for x in res}

        def get_pred(s, shape):
            x = by.get(s)
            return None if x is None else semantic.paint(x["pred_instances"], shape, a.score_thr)
    r = semantic.evaluate(stems, get_pred, get_gt, dedup, crops, K)
    r.update(score_thr=None if a.pred_dir else a.score_thr, eval_seconds=round(time.time() - t0, 1))
    write_json(a.out, r)
    print(f"mIoU {r['mIoU']:.2f}  mIoU_pest {r['mIoU_pest']:.2f}  fg_IoU {r['fg_IoU']:.2f}  missing {len(r['missing_predictions'])}  -> {a.out}")


if __name__ == "__main__":
    main()
