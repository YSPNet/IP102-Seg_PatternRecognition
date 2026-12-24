import argparse
import collections
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pycocotools import mask as mu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ip102seg_eval.common import ANNOTATIONS

STYLE = dict(
    palette=[(255, 0, 190), (0, 235, 255), (255, 160, 0), (100, 255, 0), (170, 90, 255), (255, 235, 0)],
    opacity=0.5,
    edge=(255, 255, 0),
    halo=(0, 0, 0),
    edge_px=1,
    halo_px=3,
    ref_side=600,
    font_px=13,
    font_min_px=8,
    tag_max_share=0.15,
    jpeg_quality=90,
)
_FONTS = {}


def find_font(path=None):
    if path:
        return path
    try:
        import matplotlib
        f = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
        if os.path.exists(f):
            return f
    except ImportError:
        pass
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"):
        try:
            ImageFont.truetype(f, 10)
            return f
        except OSError:
            pass
    sys.exit("DejaVu Sans not found: install matplotlib, or give --font with a TrueType file")


def font(path, px):
    if (path, px) not in _FONTS:
        _FONTS[path, px] = ImageFont.truetype(path, px)
    return _FONTS[path, px]


def decode(a, h, w):
    r = a["segmentation"]
    if isinstance(r, list):
        r = mu.merge(mu.frPyObjects(r, h, w))
    elif isinstance(r["counts"], list):
        r = mu.frPyObjects(r, h, w)
    m = mu.decode(r)
    assert m.shape == (h, w), (a["id"], m.shape, (h, w))
    return m.astype(bool)


def render(rgb, anns, names, font_file, st=STYLE):
    h, w = rgb.shape[:2]
    s = max(1.0, max(h, w) / st["ref_side"])
    fill = np.zeros_like(rgb)
    union = np.zeros((h, w), bool)
    contours, tags = [], {}
    for k, a in enumerate(anns):
        m = decode(a, h, w)
        if not m.any():
            continue
        col = tuple(st["palette"][k % len(st["palette"])])
        fill[m] = col
        union |= m
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        contours += list(cs)
        ys, xs = np.nonzero(m)
        c = a["category_id"]
        if c in tags:
            tags[c][0], tags[c][1] = min(tags[c][0], int(xs.min())), min(tags[c][1], int(ys.min()))
        else:
            tags[c] = [int(xs.min()), int(ys.min()), col]
    out = rgb.astype(np.float32)
    out[union] = out[union] * (1 - st["opacity"]) + fill[union] * st["opacity"]
    out = np.round(out).astype(np.uint8)
    edges = np.zeros((h, w, 4), np.uint8)
    cv2.drawContours(edges, contours, -1, (*st["halo"], 255), max(1, round(st["halo_px"] * s)))
    cv2.drawContours(edges, contours, -1, (*st["edge"], 255), max(1, round(st["edge_px"] * s)))
    layer = Image.fromarray(edges, "RGBA")
    d = ImageDraw.Draw(layer)
    pad = max(1, round(2 * s))
    placed = []
    for c, (x, y, col) in tags.items():
        text = names[c]
        px = max(st["font_min_px"], round(st["font_px"] * s))
        while True:
            l, t, r, b = d.textbbox((0, 0), text, font=font(font_file, px))
            if r - l + 2 * pad <= w or px <= st["font_min_px"]:
                break
            px -= 1
        tw, th = r - l + 2 * pad, b - t + 2 * pad
        if th > st["tag_max_share"] * h:
            continue
        y = y - th if y - th >= 0 else y
        x, y = min(max(0, x), max(0, w - tw)), min(max(0, y), max(0, h - th))
        moved = True
        while moved:
            moved = False
            for X0, Y0, X1, Y1 in placed:
                if x < X1 and X0 < x + tw and y < Y1 and Y0 < y + th and Y1 + th <= h:
                    y, moved = Y1, True
        placed.append((x, y, x + tw, y + th))
        d.rectangle((x, y, x + tw - 1, y + th - 1), fill=(*col, 255))
        dark = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2] > 140
        d.text((x + pad - l, y + pad - t), text, font=font(font_file, px), fill=(0, 0, 0, 255) if dark else (255, 255, 255, 255))
    return Image.alpha_composite(Image.fromarray(out).convert("RGBA"), layer).convert("RGB")


def _job(t):
    sp, im, anns, names, a = t
    out = os.path.join(a["out_dir"], sp, os.path.splitext(im["file_name"])[0] + ".jpg")
    if os.path.exists(out) and not a["force"]:
        return 0
    with Image.open(os.path.join(a["img_dir"], im["file_name"])) as I:
        rgb = np.array(I.convert("RGB"))
    if rgb.shape[:2] != (im["height"], im["width"]):
        raise SystemExit(f"{im['file_name']}: the image is {rgb.shape[1]}x{rgb.shape[0]}, the annotation says "
                         f"{im['width']}x{im['height']}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp.jpg"
    render(rgb, anns, names, a["font"]).save(tmp, quality=STYLE["jpeg_quality"], optimize=True)
    os.replace(tmp, out)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--ann-dir", default=ANNOTATIONS)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--font", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    opts = dict(img_dir=a.img_dir, out_dir=a.out_dir, font=find_font(a.font), force=a.force)
    for sp in a.splits:
        d = json.load(open(os.path.join(a.ann_dir, f"{sp}.json")))
        names = {c["id"]: c["name"] for c in d["categories"]}
        by = collections.defaultdict(list)
        for x in d["annotations"]:
            by[x["image_id"]].append(x)
        jobs = [(sp, im, sorted(by[im["id"]], key=lambda x: x["id"]), names, opts) for im in d["images"]]
        with Pool(a.workers) as pool:
            n = sum(pool.imap_unordered(_job, jobs, chunksize=8))
        print(sp, len(jobs), "images,", n, "overlays written")


if __name__ == "__main__":
    main()
