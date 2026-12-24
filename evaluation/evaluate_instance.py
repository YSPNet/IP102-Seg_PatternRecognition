import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ip102seg_eval import instance
from ip102seg_eval.common import ANNOTATIONS, read_predictions, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ann-dir", default=ANNOTATIONS)
    ap.add_argument("--boxes-from-masks", action="store_true")
    ap.add_argument("--no-boundary", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    kind, preds = read_predictions(a.pred)
    r = instance.evaluate(a.ann_dir, kind, preds, boundary=not a.no_boundary, boxes_from_masks=a.boxes_from_masks)
    r["eval_seconds"] = round(time.time() - t0, 1)
    write_json(a.out, r)
    s, b = r.get("segm") or {}, r.get("bbox") or {}
    print(f"mask AP {s.get('AP')}  box AP {b.get('AP')}  Boundary AP {(r.get('boundary') or {}).get('AP')}  -> {a.out}")


if __name__ == "__main__":
    main()
