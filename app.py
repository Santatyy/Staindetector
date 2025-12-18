import streamlit as st
import cv2
import numpy as np


class CleanlinessDetector:
    def __init__(self, image_file):
        file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
        self.img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if self.img is None:
            raise ValueError("Error loading image")

    def process(self):
        gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        bin_img = cv2.adaptiveThreshold(
            blur, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            11, 2
        )

        k = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, k, iterations=1)

        return mask

    def calculate_score(self, mask):
        dirty_px = cv2.countNonZero(mask)
        total_px = mask.shape[0] * mask.shape[1]

        dirty = (dirty_px / total_px) * 100
        clean = 100 - dirty

        return clean, dirty


st.set_page_config(page_title="Surface Stain Detector", layout="centered")

st.title("Surface Stain Detector")
st.caption("© 2025 Pannawit Sripratchayaprapha")

st.write("Upload an image to estimate surface contamination using OpenCV.")
st.info("Use case: basic surface inspection for quality control.")

uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file:
    detector = CleanlinessDetector(uploaded_file)

    st.image(uploaded_file, caption="Original image", use_container_width=True)
    st.write("Processing...")

    mask = detector.process()
    clean, dirty = detector.calculate_score(mask)

    st.image(mask, caption="Detected stain regions", use_container_width=True)

    c1, c2 = st.columns(2)
    c1.metric("Cleanliness", f"{clean:.2f}%")
    c2.metric("Contamination", f"{dirty:.2f}%", delta_color="inverse")

    if clean > 85:
        st.success("🙂")
    else:
        st.error("🙏 😭")
