import collections
import contextlib
import io

import numpy as np
from pycocotools import mask as mu
from pycocotools.cocoeval import COCOeval

from .common import enc

GRID = [round(x, 2) for x in np.arange(0, 0.96, 0.05)]


def _rle(r):
    return {"size": r["size"], "counts": r["counts"].encode("ascii") if isinstance(r["counts"], str) else r["counts"]}


def xyxy_to_xywh(b):
    return [b[0], b[1], b[2] - b[0], b[3] - b[1]]


def match_image(preds, gts, kind, thr=0.5):
    order = sorted(range(len(preds)), key=lambda i: -preds[i].get("score", 1.0))
    crowd = [int(g.get("iscrowd", 0)) for g in gts]
    ngt = sum(1 for c in crowd if not c)
    res = {"tp": 0, "fp": 0, "fn": ngt, "ignored": 0, "ious_tp": [], "gt_best": [0.0] * len(gts)}
    if not preds:
        return res
    if not gts:
        res["fp"] = len(preds)
        return res
    if kind == "bbox":
        d = [xyxy_to_xywh(preds[i]["box"]) for i in order]
        g = [a["bbox"] for a in gts]
    else:
        d = [_rle(preds[i]["rle"]) for i in order]
        g = [_rle(a["segmentation"]) for a in gts]
    iou = np.asarray(mu.iou(d, g, crowd), dtype=float).reshape(len(d), len(g))
    used = [False] * len(gts)
    for r in range(len(d)):
        best, bj = thr, -1
        for j in range(len(gts)):
            if crowd[j] or used[j]:
                continue
            if iou[r, j] >= best:
                best, bj = iou[r, j], j
        if bj >= 0:
            used[bj] = True
            res["tp"] += 1; res["ious_tp"].append(float(iou[r, bj])); res["gt_best"][bj] = float(iou[r, bj])
            continue
        if any(crowd[j] and iou[r, j] >= thr for j in range(len(gts))):
            res["ignored"] += 1
        else:
            res["fp"] += 1
    res["fn"] = ngt - res["tp"]
    cov = [0.0] * len(gts)
    taken = set()
    pairs = sorted(((iou[r, j], r, j) for r in range(len(d)) for j in range(len(gts)) if not crowd[j]), reverse=True)
    done_g = set()
    for v, r, j in pairs:
        if r in taken or j in done_g or v <= 0:
            continue
        taken.add(r); done_g.add(j); cov[j] = float(v)
    res["gt_best"] = [cov[j] for j in range(len(gts)) if not crowd[j]]
    return res


def summarize(per_image):
    tp = sum(r["tp"] for r in per_image); fp = sum(r["fp"] for r in per_image); fn = sum(r["fn"] for r in per_image)
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    cov = [v for r in per_image for v in r["gt_best"]]
    ious = [v for r in per_image for v in r["ious_tp"]]
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": rc, "f1": f1,
            "miou_cover": float(np.mean(cov)) if cov else 0.0, "miou_tp": float(np.mean(ious)) if ious else 0.0}


def bootstrap_ci(per_image, key="f1", n=1000, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(per_image))
    vals = []
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        vals.append(summarize([per_image[i] for i in s])[key])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def nms(scores, rles):
    keep, kr = [], []
    for i in np.argsort(-np.asarray(scores, float), kind="stable"):
        e = enc(rles[i])
        if mu.area(e) == 0:
            continue
        if kr and max(mu.iou([e], kr, [0] * len(kr))[0]) > 0.5:
            continue
        kr.append(e); keep.append(dict(score=float(scores[i]), rle=dict(size=e["size"], counts=e["counts"].decode()), box=[0, 0, 1, 1]))
    return keep


def detections(kind, preds, image_ids, apply_nms):
    out = {i: [] for i in image_ids}
    if kind == "mmdet":
        for p in preds:
            if int(p["img_id"]) in out:
                inst = p["pred_instances"]
                out[int(p["img_id"])] = nms(inst["scores"], inst.get("masks") or [])
        return out
    by = collections.defaultdict(list)
    for d in preds:
        by[int(d["image_id"])].append(d)
    for i, ds in by.items():
        if i not in out:
            continue
        if apply_nms:
            out[i] = nms([d.get("score", 1.0) for d in ds], [d["segmentation"] for d in ds])
        else:
            out[i] = [dict(score=float(d.get("score", 1.0)), rle=d["segmentation"], box=[0, 0, 1, 1]) for d in ds]
    return out


def choose_threshold(val, gv_by):
    f1s = [summarize([match_image([d for d in val[i] if d["score"] >= t], gv_by[i], "segm", 0.5) for i in gv_by])["f1"] for t in GRID]
    return GRID[int(np.argmax(f1s))], f1s


def coco_ap(G, dts):
    if not dts:
        return dict(AP=0.0, AP50=0.0, AP75=0.0, AR100=0.0)
    with contextlib.redirect_stdout(io.StringIO()):
        E = COCOeval(G, G.loadRes(dts), "segm"); E.params.maxDets = [1, 10, 100]; E.evaluate(); E.accumulate(); E.summarize()
    return dict(AP=float(E.stats[0]), AP50=float(E.stats[1]), AP75=float(E.stats[2]), AR100=float(E.stats[8]))


def evaluate(G, test, thr, trained, label_of, boot=1000):
    gt_by = {i: G.loadAnns(G.getAnnIds(imgIds=i)) for i in G.getImgIds()}
    assert set(test) == set(gt_by), "predictions must cover exactly the test images"
    out = dict(score_thr=thr)
    kept = {i: [d for d in test[i] if d["score"] >= thr] for i in test}
    per = {i: match_image(kept[i], gt_by[i], "segm", 0.5) for i in gt_by}
    sm = summarize(list(per.values()))
    out.update({k: sm[k] for k in ("precision", "recall", "f1", "miou_cover", "tp", "fp", "fn")})
    out["f1_ci"] = bootstrap_ci(list(per.values()), "f1", boot)
    n = {i: sum(1 for g in gt_by[i] if not g.get("iscrowd", 0)) for i in gt_by}
    for sub, ids in (("single", [i for i in gt_by if n[i] == 1]), ("multi", [i for i in gt_by if n[i] > 1])):
        s2 = summarize([per[i] for i in ids]); out[f"f1_{sub}"] = s2["f1"]; out[f"recall_{sub}"] = s2["recall"]; out[f"precision_{sub}"] = s2["precision"]
    out["empty_img_rate"] = float(np.mean([len(kept[i]) == 0 for i in kept])); out["preds_per_img"] = float(np.mean([len(kept[i]) for i in kept]))
    out["count_exact"] = float(np.mean([len(kept[i]) == n[i] for i in kept]))
    mk = lambda dd: [dict(image_id=i, category_id=1, score=d["score"], segmentation=d["rle"]) for i in dd for d in dd[i]]
    ap_thr = coco_ap(G, mk(kept))
    if trained:
        out.update(coco_ap(G, mk(test))); out["AP_at_thr"] = ap_thr["AP"]
    else:
        out.update(ap_thr)
    tp = fp = fn = 0
    for i in gt_by:
        g = label_of(i)
        p = np.zeros(g.shape, bool)
        for d in kept[i]:
            p |= mu.decode(enc(d["rle"])).astype(bool)
        v = g != 255; fg = (g > 0) & v
        tp += int((p & fg).sum()); fp += int((p & v & ~fg).sum()); fn += int((~p & fg).sum())
    out["fg_IoU"] = 100.0 * tp / max(tp + fp + fn, 1)
    return out
