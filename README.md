# IP102-Seg

Instance masks for the insect pests in the detection subset of IP102: 25,677 instances on 18,976 images,
in 97 of the 102 IP102 classes and one further class, `other_insect`.

The images are not included. Download IP102 from https://github.com/xpwu95/IP102 and use the images in
`Detection/VOC2007/JPEGImages`. To check the download:

```bash
python evaluation/check_images.py --img-dir /path/to/IP102/Detection/VOC2007/JPEGImages
```

## Contents

| Path | Contents |
|---|---|
| `annotations/train.json`, `val.json`, `test.json` | instance annotations of the three splits, COCO format |
| `annotations/test_dedup.json` | the test images without a near-duplicate in the training and validation splits |
| `annotations/val100_image_ids.json` | 100 validation images for choosing a score threshold |
| `annotations/images_md5.tsv` | file name, split and MD5 of every image |
| `masks/` | the masks as binary PNG files, with `index.csv` |
| `auxiliary/` | an additional training set on images of the IP102 classification part |
| `evaluation/` | evaluation code |
| `SHA256SUMS.txt` | the SHA-256 checksum of every file |

## Annotations

| File | Images | Instances |
|---|---:|---:|
| `train.json` | 13,644 | 18,295 |
| `val.json` | 1,534 | 1,992 |
| `test.json` | 3,798 | 5,390 |

`test.json` holds the test split of the IP102 detection subset, and `train.json` and `val.json` divide its trainval
split. Every mask is a run-length encoded `segmentation`. The fields:

- `images`: `id`, `file_name` (the IP102 file), `width`, `height`, `ip102_id`
- `annotations`: `id`, `image_id`, `category_id`, `segmentation`, `area` (pixels of the mask), `bbox` (x, y, width,
  height), `iscrowd` (always 0), `ip102_instance_id`
- `categories`: `id`, `name`, `supercategory` (the crop), `crop_group` (`FC` field crops, `EC` economic crops)

Categories 1 to 102 are the IP102 classes, and category 103 is `other_insect`, with supercategory and crop group
`other`. `bbox` is the IP102 box of the instance, or the tight box of its mask where the instance has no IP102 box.
`ip102_instance_id` names the instance and its mask files: `<image>_<nnn>` is the instance of box `nnn` (counted from 0) in the IP102 annotation file of the image, and `<image>_x<nnn>` an instance without an IP102 box.
`IP083000677.jpg` (train) and `IP040001201.jpg` (val) have no instance.

`test_dedup.json` is `test.json` without the 710 test images that have a near-duplicate among the
training and validation images (64-bit perceptual hash, Hamming distance at most 4).

```python
from pycocotools.coco import COCO

coco = COCO("annotations/train.json")
anns = coco.loadAnns(coco.getAnnIds(imgIds=coco.getImgIds()[0]))
mask = coco.annToMask(anns[0])
```

## Binary masks

`masks/instances/<split>/<ip102_instance_id>.png` holds one mask per instance (25,677 files), and
`masks/images/<split>/<image stem>.png` one mask per image (18,976 files) with all its instances. Each is a 1-bit
PNG at the size of its image, 1 (white) on the insect and 0 (black) elsewhere. Instance masks can overlap.

`masks/index.csv` has one row per instance: `split`, `image`, `instance_id`, `annotation_id`, `category_id`,
`category`, `area` and `mask`, the path of its instance mask in `masks/`.

## Auxiliary training set

`auxiliary/ip102seg_ext_train.json` holds 49,445 instance masks and 25,706 ignore regions on
28,282 images of the classification part of IP102, in 97 of the categories above. It is for
training only. Exclude the ignore regions (`iscrowd` 1) from training instead of treating them as background. Copies
and near-duplicates of the images of the three splits are left out. Besides the COCO fields, each image has
`ip102_cls_id`, `ip102_cls_split` and `image_label`, its id, split and class in the classification part, and each
instance has `ext_instance_id`.

The images are those of `ip102_v1.1/images` in IP102. To check them:

```bash
python evaluation/check_images.py --img-dir /path/to/ip102_v1.1/images --list auxiliary/images_md5.tsv
```

## Evaluation

```bash
pip install -r evaluation/requirements.txt
```

Each command scores predictions on `test.json` and writes one JSON record. Reading a `results.pkl` of MMDetection needs
PyTorch and MMDetection as well.

**Instance segmentation**: COCO mask and box AP, Boundary AP, AP on `test_dedup.json`, per crop and per class.

```bash
python evaluation/evaluate_instance.py --pred results.pkl --out record.json
```

`--pred` takes the `results.pkl` that `tools/test.py ... --out results.pkl` of MMDetection 3 writes, or a COCO results
file (`.json`: `image_id`, `category_id`, `score`, `segmentation` as RLE, `bbox` as x, y, width, height). In a
`results.pkl`, label `l` is the `l`-th category in ascending order of id. `--boxes-from-masks` scores the tight boxes of
the masks, for a model that predicts no boxes, and `--no-boundary` skips Boundary AP. Boundary AP matches by the
minimum of mask IoU and boundary IoU, with a boundary width of 2% of the image diagonal.

**Semantic segmentation**: mIoU over background and all categories, over the pest categories and over the 102 IP102
classes, pest-versus-background IoU, the share of single-class test images whose majority predicted class is right,
per crop and on `test_dedup.json`.

```bash
python evaluation/evaluate_semantic.py --pred-dir predictions/ --out record.json
```

`--pred-dir` holds one label map per test image, `<image stem>.png`, with 0 for background and the category id for a
pest. The reference label maps are made from `test.json`, with 255 (ignored) where masks of different categories
overlap. `--pred results.pkl` scores an instance model instead, painting its masks with a score of at least
`--score-thr` (default 0.5) in ascending order of score. `python evaluation/make_semantic_labels.py --out-dir DIR`
writes the label maps of all splits, for training.

**Class-agnostic segmentation**: every category counts as one class. F1, precision and recall at mask IoU 0.5, with a
95% bootstrap interval of F1, the mean best IoU per reference instance, class-agnostic mask AP and pest-versus-background
IoU.

```bash
python evaluation/evaluate_agnostic.py --pred results.pkl --val-pred val100_results.pkl --out record.json
python evaluation/evaluate_agnostic.py --pred masks.json --out record.json
```

With `--val-pred`, predictions on the images of `annotations/val100_image_ids.json`, the score threshold is the one of
0, 0.05, ..., 0.95 with the best F1 on these images. `--score-thr` sets it instead, and without either it is 0.
Predictions without a score get the score 1. Class labels of MMDetection predictions are dropped, and duplicates are
removed by mask NMS (IoU above 0.5), which `--nms` applies to a COCO results file as well.

## Overlays

```bash
python evaluation/draw_overlays.py --img-dir /path/to/IP102/Detection/VOC2007/JPEGImages --out-dir overlays
```

draws one JPEG per image into `overlays/<split>/`, with every instance filled in its own colour and outlined, and the
name of each class. The lettering is DejaVu Sans from matplotlib, or the TrueType file given by `--font`.

## Licence

The annotations, the masks and the auxiliary training set are released under CC BY-NC 4.0 (`LICENSE-DATA`), and the
code in `evaluation/` under the MIT License (`LICENSE`). The IP102 images, boxes and class labels remain under the
terms of IP102.

## IP102

```bibtex
@inproceedings{wu2019ip102,
  title={{IP102}: A Large-Scale Benchmark Dataset for Insect Pest Recognition},
  author={Wu, Xiaoping and Zhan, Chi and Lai, Yu-Kun and Cheng, Ming-Ming and Yang, Jufeng},
  booktitle={IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={8779--8788},
  year={2019}
}
```
