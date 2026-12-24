# Third-party notices

The evaluation code is licensed under the MIT License (`../LICENSE`). It builds on the following work.

- **pycocotools** (Microsoft COCO Toolbox, code written by Piotr Dollar and Tsung-Yi Lin). The package calls it throughout,
  and `BoundaryCOCOeval.computeIoU` in `ip102seg_eval/instance.py` follows its method `COCOeval.computeIoU`. pycocotools is
  licensed under the Simplified BSD License: https://github.com/cocodataset/cocoapi/blob/master/license.txt
- **Boundary IoU.** The boundary of a mask (`_boundary` in `ip102seg_eval/instance.py`) follows the definition in
  B. Cheng, R. Girshick, P. Dollár, A. C. Berg and A. Kirillov, "Boundary IoU: Improving Object-Centric Image Segmentation
  Evaluation", IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2021, pp. 15329-15337,
  https://doi.org/10.1109/cvpr46437.2021.01508
