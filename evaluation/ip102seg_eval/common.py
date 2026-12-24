import contextlib
import io
import json
import os
import pickle

from pycocotools.coco import COCO

ANNOTATIONS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "annotations")


def load_coco(src):
    with contextlib.redirect_stdout(io.StringIO()):
        if isinstance(src, dict):
            coco = COCO()
            coco.dataset = src
            coco.createIndex()
            return coco
        return COCO(src)


def agnostic_reference(path, image_ids=None):
    d = json.load(open(path))
    if image_ids is not None:
        keep = set(image_ids)
        d["images"] = [im for im in d["images"] if im["id"] in keep]
        d["annotations"] = [a for a in d["annotations"] if a["image_id"] in keep]
    d["categories"] = [dict(id=1, name="pest", supercategory="pest")]
    for a in d["annotations"]:
        a["category_id"] = 1
    return load_coco(d)


def enc(r):
    return {"size": list(r["size"]), "counts": r["counts"] if isinstance(r["counts"], bytes) else r["counts"].encode()}


def read_predictions(path):
    if path.endswith(".json"):
        return "coco", json.load(open(path))
    return "mmdet", pickle.load(open(path, "rb"))


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)
