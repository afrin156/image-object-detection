"""Object detection with a pretrained YOLO model."""
import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolo11n.pt")  # downloads on first run


def preprocess(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Not a valid image")
    scale = 1280 / max(image.shape[:2])
    return cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image


def detect(image: np.ndarray, confidence: float = 0.25):
    result = model.predict(image, conf=confidence, verbose=False)[0]
    output, found = image.copy(), []
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        label, score = result.names[int(box.cls)], float(box.conf)
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(output, f"{label} {score:.2f}", (x1, max(y1 - 6, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        found.append({"object": label, "confidence": round(score, 3)})
    return output, found
