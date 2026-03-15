from preprocessing import load_images
from feature_extraction import extract_features
from clustering import apply_kmeans
from autoencoder import build_autoencoder

from sklearn.metrics import silhouette_score, accuracy_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

import matplotlib.pyplot as plt
import numpy as np

from segmentation import segment_tumor
import cv2

import os
import pandas as pd

# ==============================
# LOAD DATA
# ==============================

images, labels = load_images("dataset")
print("Total Images:", len(images))


# ==============================
# RESNET FEATURE EXTRACTION
# ==============================

print("\n==============================")
print("ResNet Feature Extraction")
print("==============================")

features = extract_features(images)
print("Feature Shape:", features.shape)

kmeans_clusters = apply_kmeans(features)
kmeans_score = silhouette_score(features, kmeans_clusters)

acc1 = accuracy_score(labels, kmeans_clusters)
acc2 = accuracy_score(labels, 1 - kmeans_clusters)
resnet_accuracy = max(acc1, acc2)

print("ResNet + KMeans Silhouette:", kmeans_score)
print("ResNet + KMeans Accuracy:", resnet_accuracy)

# ==============================
# AUTOENCODER TRAINING
# ==============================

print("\n==============================")
print("Training Autoencoder...")
print("==============================")

autoencoder, encoder = build_autoencoder()

history = autoencoder.fit(images, images,
                epochs=5,
                batch_size=16,
                shuffle=True)

# ==============================
# AUTOENCODER RECONSTRUCTION
# ==============================

reconstructed = autoencoder.predict(images[:1])

plt.figure(figsize=(6,3))

plt.subplot(1,2,1)
plt.imshow(images[0])
plt.title("Original")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(reconstructed[0])
plt.title("Reconstructed")
plt.axis("off")

plt.show()

print("Extracting latent features...")

latent_features = encoder.predict(images)
latent_features = latent_features.reshape(latent_features.shape[0], -1)

print("Latent Feature Shape:", latent_features.shape)

kmeans_auto = KMeans(n_clusters=2, random_state=42)
auto_clusters = kmeans_auto.fit_predict(latent_features)

auto_silhouette = silhouette_score(latent_features, auto_clusters)

acc1 = accuracy_score(labels, auto_clusters)
acc2 = accuracy_score(labels, 1 - auto_clusters)
auto_accuracy = max(acc1, acc2)

print("Autoencoder + KMeans Silhouette:", auto_silhouette)
print("Autoencoder + KMeans Accuracy:", auto_accuracy)

# ==============================
# CONFUSION MATRIX
# ==============================

from sklearn.metrics import confusion_matrix
import seaborn as sns

cm = confusion_matrix(labels, auto_clusters)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues")
plt.title("Confusion Matrix - Autoencoder")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ==============================
# TRAINING LOSS CURVE
# ==============================

plt.figure()
plt.plot(history.history['loss'])
plt.title("Autoencoder Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()

# ==============================
# MEDICAL METRICS (Dice & IoU)
# ==============================

def dice_score(y_true, y_pred):
    intersection = np.sum(y_true * y_pred)
    return (2. * intersection) / (np.sum(y_true) + np.sum(y_pred) + 1e-8)

def iou_score(y_true, y_pred):
    intersection = np.sum(y_true * y_pred)
    union = np.sum(y_true) + np.sum(y_pred) - intersection
    return intersection / (union + 1e-8)

dice = dice_score(labels, auto_clusters)
iou = iou_score(labels, auto_clusters)

print("Dice Score:", dice)
print("IoU Score:", iou)


# ==============================
# PCA VISUALIZATION
# ==============================

print("\nGenerating PCA Visualization...")

pca = PCA(n_components=2)
reduced_features = pca.fit_transform(features)

plt.figure()
plt.scatter(reduced_features[:, 0],
            reduced_features[:, 1],
            c=kmeans_clusters)
plt.title("ResNet Clusters (PCA)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.show()


# ==============================
# PERFORMANCE TABLE
# ==============================

print("\n==============================")
print("FINAL PERFORMANCE COMPARISON")
print("==============================")
print("Method\t\tAccuracy\tSilhouette")
print(f"ResNet\t\t{resnet_accuracy:.4f}\t{kmeans_score:.4f}")
print(f"Autoencoder\t{auto_accuracy:.4f}\t{auto_silhouette:.4f}")


# ==============================
# ACCURACY COMPARISON GRAPH
# ==============================

methods = ["ResNet", "Autoencoder"]
accuracies = [resnet_accuracy, auto_accuracy]

plt.figure()
plt.bar(methods, accuracies)
plt.title("Accuracy Comparison")
plt.ylabel("Accuracy")
plt.show()

# ==============================
# TUMOR SEGMENTATION WITH VALIDATION
# ==============================

print("\nGenerating Tumor Segmentation...")

sample_img = (images[0] * 255).astype("uint8")

segmented_mask, tumor_cluster = segment_tumor(sample_img)

tumor_mask = (segmented_mask == tumor_cluster)

# Calculate tumor area ratio
tumor_area = np.sum(tumor_mask)
total_area = tumor_mask.size
tumor_ratio = tumor_area / total_area

print("Tumor Area Ratio:", tumor_ratio)

# Apply threshold validation (5%)
if tumor_ratio > 0.05:
    highlight = sample_img.copy()
    highlight[tumor_mask] = [255, 0, 0]
    tumor_detected = True
else:
    highlight = sample_img.copy()
    tumor_detected = False

plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.imshow(sample_img)
plt.title("Original MRI")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(highlight)
if tumor_detected:
    plt.title("Tumor Highlighted")
else:
    plt.title("No Significant Tumor Detected")
plt.axis("off")

plt.show()


# ==============================
# STEP 2: SAVE OUTPUT IMAGES
# ==============================

if not os.path.exists("results"):
    os.makedirs("results")

cv2.imwrite("results/original.png", sample_img)
cv2.imwrite("results/tumor_highlighted.png", highlight)

print("Images saved in results folder.")


# ==============================
# STEP 3: SAVE PERFORMANCE METRICS
# ==============================


results_data = {
    "Method": ["ResNet", "Autoencoder"],
    "Accuracy": [resnet_accuracy, auto_accuracy],
    "Silhouette": [kmeans_score, auto_silhouette],
    "Dice": ["-", dice],
    "IoU": ["-", iou]
}

df = pd.DataFrame(results_data)
df.to_csv("results/performance.csv", index=False)

print("Performance metrics saved in results/performance.csv")