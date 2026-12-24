import copy
import os
import sys

import cv2
import numpy as np
from pycocotools import mask as mu
from pycocotools.cocoeval import COCOeval

from .common import load_coco

STATS = ["AP", "AP50", "AP75", "APs", "APm", "APl"]
VIEWS = ("test_dedup",)


class Quiet:
    def __enter__(self):
        self._o = sys.stdout
        sys.stdout = open(os.devnull, "w")

    def __exit__(self, *a):
        sys.stdout.close()
        sys.stdout = self._o


def load_preds(kind, preds, cat_ids, boxes_from_masks=False):
    box, seg = [], []
    if kind == "mmdet":
        n_img = len(preds)
        for p in preds:
            inst = p["pred_instances"]
            b = np.asarray(inst["bboxes"], dtype=float)
            s = np.asarray(inst["scores"], dtype=float)
            lab = np.asarray(inst["labels"], dtype=int)
            masks = inst.get("masks")
            for i in range(len(s)):
                x1, y1, x2, y2 = b[i]
                base = dict(image_id=int(p["img_id"]), category_id=cat_ids[lab[i]], score=float(s[i]))
                box.append(dict(base, bbox=[x1, y1, x2 - x1, y2 - y1]))
                if masks is not None and len(masks) > i:
                    r = masks[i]
                    if isinstance(r["counts"], bytes):
                        r = dict(r, counts=r["counts"].decode())
                    seg.append(dict(base, segmentation=r))
    else:
        n_img = len({int(d["image_id"]) for d in preds})
        for d in preds:
            base = dict(image_id=int(d["image_id"]), category_id=int(d["category_id"]), score=float(d["score"]))
            if "bbox" in d:
                box.append(dict(base, bbox=[float(v) for v in d["bbox"]]))
            if "segmentation" in d:
                r = d["segmentation"]
                if isinstance(r["counts"], bytes):
                    r = dict(r, counts=r["counts"].decode())
                seg.append(dict(base, segmentation=r))
    if boxes_from_masks:
        box = []
        for s in seg:
            r = s["segmentation"]
            e = {"size": r["size"], "counts": r["counts"].encode() if isinstance(r["counts"], str) else r["counts"]}
            if mu.area(e) == 0:
                continue
            box.append(dict(image_id=s["image_id"], category_id=s["category_id"], score=s["score"],
                            bbox=[float(v) for v in mu.toBbox(e)]))
    return n_img, box, seg


def run_eval(gt, res, iou_type, img_ids=None, cat_ids=None, boundary=False):
    if not res:
        return None, None
    keep = set(gt.getImgIds())
    res = [x for x in res if x["image_id"] in keep]
    with Quiet():
        dt = gt.loadRes(copy.deepcopy(res))
        ev = BoundaryCOCOeval(gt, dt, "segm") if boundary else COCOeval(gt, dt, iou_type)
        if img_ids is not None:
            ev.params.imgIds = sorted(img_ids)
        if cat_ids is not None:
            ev.params.catIds = sorted(cat_ids)
        ev.evaluate(); ev.accumulate(); ev.summarize()
    stats = {n: round(float(ev.stats[i]) * 100, 2) for i, n in enumerate(STATS)}
    prec = ev.eval["precision"]
    per_cat = {}
    for k, cid in enumerate(ev.params.catIds):
        p = prec[:, :, k, 0, -1]
        p = p[p > -1]
        per_cat[cid] = round(float(p.mean()) * 100, 2) if p.size else None
    return stats, per_cat


def _boundary(mask, dil_ratio=0.02):
    h, w = mask.shape
    d = max(1, int(round(dil_ratio * np.sqrt(h * h + w * w))))
    pad = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ero = cv2.erode(pad, np.ones((3, 3), np.uint8), iterations=d)[1:h + 1, 1:w + 1]
    return mask - ero


class BoundaryCOCOeval(COCOeval):
    _cache = {}

    def _bd(self, ann, key):
        if key not in self._cache:
            r = ann["segmentation"]
            if isinstance(r, list):
                h, w = self.cocoGt.imgs[ann["image_id"]]["height"], self.cocoGt.imgs[ann["image_id"]]["width"]
                r = mu.merge(mu.frPyObjects(r, h, w))
            elif isinstance(r["counts"], str):
                r = dict(r, counts=r["counts"].encode())
            m = mu.decode(r).astype(np.uint8)
            self._cache[key] = mu.encode(np.asfortranarray(_boundary(m)))
        return self._cache[key]

    def computeIoU(self, imgId, catId):
        p = self.params
        gt = self._gts[imgId, catId]
        dt = self._dts[imgId, catId]
        if len(gt) == 0 and len(dt) == 0:
            return []
        inds = np.argsort([-d["score"] for d in dt], kind="mergesort")
        dt = [dt[i] for i in inds][:p.maxDets[-1]]
        if len(gt) == 0 or len(dt) == 0:
            return []
        g = [x["segmentation"] for x in gt]
        d = [x["segmentation"] for x in dt]
        crowd = [int(o["iscrowd"]) for o in gt]
        miou = mu.iou(d, g, crowd)
        gb = [self._bd(x, ("g", id(self.cocoGt), x["id"])) for x in gt]
        db = [self._bd(x, ("d", id(self.cocoDt), x["id"])) for x in dt]
        biou = mu.iou(db, gb, crowd)
        return np.minimum(miou, biou)


def evaluate(ann_dir, kind, preds, boundary=True, boxes_from_masks=False):
    gts = {n: load_coco(os.path.join(ann_dir, n + ".json")) for n in ("test",) + VIEWS}
    gt = gts["test"]
    cat_ids = sorted(gt.getCatIds())
    crops = {}
    for c in gt.loadCats(cat_ids):
        if c.get("crop_group") not in ("FC", "EC"):
            continue
        crops.setdefault(c["supercategory"], []).append(c["id"])
        crops.setdefault(c["crop_group"], []).append(c["id"])
    names = {c["id"]: c["name"] for c in gt.loadCats(cat_ids)}
    ip102_ids = [c for c in cat_ids if c <= 102]
    n_img, box, seg = load_preds(kind, preds, cat_ids, boxes_from_masks)
    r = dict(images=n_img, n_box=len(box), n_seg=len(seg))
    r["bbox"], pc_box = run_eval(gt, box, "bbox")
    r["segm"], pc_seg = run_eval(gt, seg, "segm")
    if seg:
        if boundary:
            BoundaryCOCOeval._cache = {}
            r["boundary"], _ = run_eval(gt, seg, "segm", boundary=True)
        r["segm_dedup"], _ = run_eval(gts["test_dedup"], seg, "segm", img_ids=gts["test_dedup"].getImgIds())
        r["bbox_dedup"], _ = run_eval(gts["test_dedup"], box, "bbox", img_ids=gts["test_dedup"].getImgIds())
        r["crops"] = {c: run_eval(gt, seg, "segm", cat_ids=ids)[0]["AP"] for c, ids in crops.items()}
        if len(ip102_ids) < len(cat_ids):
            r["segm_ip102"], _ = run_eval(gt, seg, "segm", cat_ids=ip102_ids)
            r["bbox_ip102"], _ = run_eval(gt, box, "bbox", cat_ids=ip102_ids)
    r["per_class"] = {str(c): dict(name=names[c], bbox_AP=pc_box.get(c) if pc_box else None,
                                   segm_AP=pc_seg.get(c) if pc_seg else None) for c in cat_ids}
    return r
