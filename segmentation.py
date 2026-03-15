import cv2
import numpy as np
from sklearn.cluster import KMeans

def segment_tumor(image):

    img = cv2.resize(image, (224, 224))
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_gray = img_gray / 255.0

    pixel_values = img_gray.reshape((-1, 1))

    kmeans = KMeans(n_clusters=3, random_state=42)
    labels = kmeans.fit_predict(pixel_values)

    segmented = labels.reshape(img_gray.shape)

    cluster_means = []
    cluster_areas = []

    for i in range(3):
        cluster_pixels = img_gray[segmented == i]
        cluster_means.append(np.mean(cluster_pixels))
        cluster_areas.append(len(cluster_pixels))

    # Choose bright cluster BUT ignore very large areas (background/skull)
    sorted_clusters = np.argsort(cluster_means)[::-1]

    for cluster_id in sorted_clusters:
        area_ratio = cluster_areas[cluster_id] / img_gray.size
        if 0.01 < area_ratio < 0.4:  # ignore too small or too large
            tumor_cluster = cluster_id
            break

    return segmented, tumor_cluster