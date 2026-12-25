"""Evaluate on a labelled dataset (default: COCO128, downloaded automatically)."""
import sys

from ultralytics import YOLO

data = sys.argv[1] if len(sys.argv) > 1 else "coco128.yaml"
metrics = YOLO("yolo11n.pt").val(data=data, verbose=False)
print(f"Precision: {metrics.box.mp:.3f}")
print(f"Recall:    {metrics.box.mr:.3f}")
print(f"mAP50:     {metrics.box.map50:.3f}")
print(f"mAP50-95:  {metrics.box.map:.3f}")
