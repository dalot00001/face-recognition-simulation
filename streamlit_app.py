import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title="Facial Recognition Simulation", layout="centered")

st.title("Facial Recognition Simulation")
st.write("Upload an image to simulate face detection and labeling.")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    img_array = np.array(image)

    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    st.write(f"Detected {len(faces)} face(s)")

    for i, (x, y, w, h) in enumerate(faces):
        cv2.rectangle(img_array, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(img_array, f"Person {i+1}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    st.image(img_array, caption="Processed Image", use_column_width=True)
else:
    st.info("Please upload an image to begin.")

st.markdown("---")
st.subheader("About this App")
st.write("This is a simple simulation using OpenCV's Haar Cascade for face detection. It does NOT perform real identity recognition.")
