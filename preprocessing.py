import cv2
import numpy as np
import os

IMG_SIZE = 224

def load_images(folder_path):
    images = []
    labels = []

    for label in ["yes", "no"]:
        path = os.path.join(folder_path, label)
        class_num = 1 if label == "yes" else 0

        for img_file in os.listdir(path):
            img_path = os.path.join(path, img_file)
            img = cv2.imread(img_path)

            if img is not None:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = cv2.GaussianBlur(img, (5,5), 0)
                img = img / 255.0
                images.append(img)
                labels.append(class_num)

    return np.array(images), np.array(labels)