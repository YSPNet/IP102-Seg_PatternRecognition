import argparse
import collections
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ip102seg_eval import agnostic, semantic
from ip102seg_eval.common import ANNOTATIONS, agnostic_reference, read_predictions, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-pred")
    ap.add_argument("--score-thr", type=float)
    ap.add_argument("--nms", action="store_true")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--ann-dir", default=ANNOTATIONS)
    a = ap.parse_args()
    assert not (a.val_pred and a.score_thr is not None), "give --val-pred or --score-thr, not both"
    t0 = time.time()
    test_path = os.path.join(a.ann_dir, "test.json")
    G = agnostic_reference(test_path)
    kind, preds = read_predictions(a.pred)
    trained = kind == "mmdet"
    test = agnostic.detections(kind, preds, G.getImgIds(), apply_nms=trained or a.nms)
    out = dict(prediction_kind=kind, nms=trained or a.nms)
    if a.val_pred:
        ids = json.load(open(os.path.join(a.ann_dir, "val100_image_ids.json")))["image_ids"]
        GV = agnostic_reference(os.path.join(a.ann_dir, "val.json"), image_ids=ids)
        gv_by = {i: GV.loadAnns(GV.getAnnIds(imgIds=i)) for i in GV.getImgIds()}
        vkind, vpreds = read_predictions(a.val_pred)
        val = agnostic.detections(vkind, vpreds, GV.getImgIds(), apply_nms=vkind == "mmdet" or a.nms)
        thr, f1s = agnostic.choose_threshold(val, gv_by)
        out.update(thr_source="val100", val100_f1=float(max(f1s)), val100_f1_curve=[round(float(v), 4) for v in f1s])
    else:
        thr = 0.0 if a.score_thr is None else a.score_thr
        out.update(thr_source="given")
    test_d = json.load(open(test_path))
    imgs = {im["id"]: im for im in test_d["images"]}
    anns = collections.defaultdict(list)
    for x in test_d["annotations"]:
        anns[x["image_id"]].append(x)
    label_of = lambda i: semantic.render_label(imgs[i], anns[i])
    out.update(agnostic.evaluate(G, test, thr, trained, label_of, boot=a.boot))
    out["eval_seconds"] = round(time.time() - t0, 1)
    write_json(a.out, out)
    print(f"threshold {thr:.2f}  F1 {out['f1']:.3f} [{out['f1_ci'][0]:.3f}, {out['f1_ci'][1]:.3f}]  P {out['precision']:.3f}  "
          f"R {out['recall']:.3f}  cover {out['miou_cover']:.3f}  AP {out['AP'] * 100:.1f}  fg IoU {out['fg_IoU']:.1f}  -> {a.out}")


if __name__ == "__main__":
    main()
