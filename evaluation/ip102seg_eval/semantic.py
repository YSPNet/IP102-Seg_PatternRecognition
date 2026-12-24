import numpy as np
from pycocotools import mask as M


def to_rle(seg, h, w):
    if isinstance(seg, list):
        return M.merge(M.frPyObjects(seg, h, w))
    if isinstance(seg["counts"], list):
        return M.frPyObjects(seg, h, w)
    return seg


def render_label(img, anns):
    h, w = img["height"], img["width"]
    cls = np.zeros((h, w), np.uint8)
    conflict = np.zeros((h, w), bool)
    crowd = np.zeros((h, w), bool)
    for a in anns:
        m = M.decode(to_rle(a["segmentation"], h, w)).astype(bool)
        if a.get("iscrowd"):
            crowd |= m
            continue
        c = a["category_id"]
        conflict |= m & (cls != 0) & (cls != c)
        cls[m & (cls == 0)] = c
    lab = cls.copy()
    lab[conflict] = 255
    lab[crowd & (cls == 0)] = 255
    return lab


def confusion(gt, pred, K):
    v = gt != 255
    return np.bincount(gt[v].astype(np.int64) * K + pred[v].astype(np.int64), minlength=K * K).reshape(K, K)


def summarize(cm, img_stats, crops, K):
    tp = np.diag(cm).astype(float); rows = cm.sum(1).astype(float); cols = cm.sum(0).astype(float)
    union = rows + cols - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
    acc = np.where(rows > 0, tp / np.maximum(rows, 1), np.nan)
    present = rows > 0
    fg_tp = cm[1:, 1:].sum(); fg_gt = cm[1:, :].sum(); fg_pr = cm[:, 1:].sum()
    r = dict(mIoU=float(np.nanmean(iou) * 100), mIoU_pest=float(np.nanmean(iou[1:]) * 100), mIoU_ip102=float(np.nanmean(iou[1:103]) * 100),
             mAcc=float(np.nanmean(acc) * 100),
             aAcc=float(tp.sum() / cm.sum() * 100), fwIoU=float(np.nansum(rows / rows.sum() * np.nan_to_num(iou)) * 100),
             fg_IoU=float(fg_tp / (fg_gt + fg_pr - fg_tp) * 100), background_IoU=float(iou[0] * 100),
             pest_class_acc=float(np.trace(cm[1:, 1:]) / max(fg_tp, 1) * 100),
             n_classes_in_mean=int(np.sum(~np.isnan(iou))), n_classes_in_gt=int(present.sum()), K=K)
    single = [s for s in img_stats if s["single"]]
    r["image_class_acc"] = float(np.mean([s["correct"] for s in single]) * 100) if single else None
    r["n_single_class_images"] = len(single)
    r["per_class_IoU"] = {str(c): (None if np.isnan(iou[c]) else round(float(iou[c] * 100), 3)) for c in range(K)}
    r["crops"] = {g: (float(np.nanmean(iou[ids])) * 100 if not np.all(np.isnan(iou[ids])) else None) for g, ids in crops.items()}
    return r


def image_stats(gt, pred, K):
    g = [c for c in np.unique(gt) if 0 < c < 255]
    if len(g) != 1:
        return dict(single=False)
    p = pred[(pred > 0) & (gt != 255)]
    if p.size == 0:
        return dict(single=True, correct=False)
    return dict(single=True, correct=int(np.bincount(p, minlength=K).argmax()) == int(g[0]))


def paint(inst, shape, thr):
    out = np.zeros(shape, np.uint8)
    sc = inst["scores"].numpy() if hasattr(inst["scores"], "numpy") else np.asarray(inst["scores"])
    lb = inst["labels"].numpy() if hasattr(inst["labels"], "numpy") else np.asarray(inst["labels"])
    masks = inst["masks"]
    for i in np.argsort(sc, kind="stable"):
        if sc[i] < thr:
            continue
        m = masks[i]
        m = M.decode(m).astype(bool) if isinstance(m, dict) else np.asarray(m, bool)
        out[m] = lb[i] + 1
    return out


def evaluate(stems, get_pred, get_gt, dedup, crops, K):
    cm = np.zeros((K, K), np.int64); cmd = np.zeros((K, K), np.int64)
    st, std, missing = [], [], []
    for s in stems:
        gt = get_gt(s)
        pred = get_pred(s, gt.shape)
        if pred is None:
            missing.append(s); pred = np.zeros_like(gt)
        assert pred.shape == gt.shape, (s, pred.shape, gt.shape)
        c = confusion(gt, pred, K); cm += c; x = image_stats(gt, pred, K); st.append(x)
        if s in dedup:
            cmd += c; std.append(x)
    r = summarize(cm, st, crops, K)
    d = summarize(cmd, std, crops, K)
    r["dedup"] = {k: v for k, v in d.items() if k not in ("per_class_IoU",)}
    r["n_images"] = len(stems); r["missing_predictions"] = missing
    return r
