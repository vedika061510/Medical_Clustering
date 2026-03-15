import streamlit as st
import numpy as np
import cv2
import pandas as pd
import os

from segmentation import segment_tumor
from preprocessing import load_images
from feature_extraction import extract_features
from clustering import apply_kmeans
from autoencoder import build_autoencoder
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="MRI Tumor Clustering", layout="wide")

st.title("🧠 AI-Based MRI Tumor Detection System")
st.markdown("Final Year Major Project - Image Clustering for Medical Imaging")

uploaded_file = st.file_uploader("Upload MRI Image", type=["jpg","png","jpeg"])

method = st.selectbox("Select Feature Extraction Method",
                      ["ResNet + KMeans", "Autoencoder + KMeans"])

if uploaded_file is not None:

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)
    image = cv2.resize(image, (224,224))

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original MRI")
        st.image(image, channels="BGR")

    segmented_mask, tumor_cluster = segment_tumor(image)
    tumor_mask = (segmented_mask == tumor_cluster)

    tumor_area = np.sum(tumor_mask)
    total_area = tumor_mask.size
    tumor_ratio = tumor_area / total_area

    if tumor_ratio > 0.05:
        highlight = image.copy()
        highlight[tumor_mask] = [255,0,0]
        tumor_detected = True
    else:
        highlight = image.copy()
        tumor_detected = False

    with col2:
        st.subheader("Tumor Highlighted")
        st.image(highlight, channels="BGR")
        
        if tumor_detected:
            st.success("Tumor Likely Detected")
        else:
            st.info("No Significant Tumor Region Detected")

    st.divider()

    st.subheader("Model Evaluation")

    images, labels = load_images("dataset")

    if method == "ResNet + KMeans":
        features = extract_features(images)
        clusters = apply_kmeans(features)
    else:
        autoencoder, encoder = build_autoencoder()
        autoencoder.fit(images, images,
                        epochs=5,
                        batch_size=16,
                        shuffle=True,
                        verbose=0)

        latent = encoder.predict(images)
        latent = latent.reshape(latent.shape[0], -1)

        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=2, random_state=42)
        clusters = kmeans.fit_predict(latent)

    acc1 = accuracy_score(labels, clusters)
    acc2 = accuracy_score(labels, 1 - clusters)
    accuracy = max(acc1, acc2)

    st.metric("Model Accuracy", f"{accuracy:.4f}")

    if os.path.exists("results/performance.csv"):
        df = pd.read_csv("results/performance.csv")
        st.subheader("Performance Comparison")
        st.dataframe(df)

        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Performance CSV",
                           csv,
                           "performance.csv",
                           "text/csv")