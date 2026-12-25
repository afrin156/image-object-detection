import cv2
import streamlit as st

from detector import detect, preprocess

st.title("Image Classification and Object Detection")
confidence = st.slider("Confidence threshold", 0.05, 0.95, 0.25)
file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if file:
    try:
        output, found = detect(preprocess(file.getvalue()), confidence)
    except ValueError as error:
        st.error(str(error))
    else:
        st.image(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
        if found:
            st.table(found)
        else:
            st.info("No objects found.")
