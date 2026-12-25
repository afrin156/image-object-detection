# AI-Powered Image Classification and Object Detection System

Detects and labels objects in uploaded images with a pretrained YOLO11n model, showing boxes and confidence scores.

**Tech:** Python, PyTorch, OpenCV, YOLO, NumPy, Streamlit

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
python evaluate.py
```

## Evaluation
`evaluate.py` uses the labelled COCO128 sample. These images come from COCO training data, so
scores are optimistic and are not an independent test.
