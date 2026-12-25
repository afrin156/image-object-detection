# AI-Powered Image Classification and Object Detection System

Identifies objects in uploaded images using a pretrained YOLO11n model.

## Technologies
Python, PyTorch, OpenCV, YOLO, NumPy, Streamlit

## Features
- Image preprocessing and resizing
- Bounding boxes, labels and confidence scores
- Adjustable confidence threshold
- Evaluation script for precision, recall and mAP

## How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
python evaluate.py
```

## Note
The default evaluation uses COCO128, which comes from the model's training data, so scores are optimistic.
