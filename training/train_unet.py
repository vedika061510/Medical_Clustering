import numpy as np
import cv2
import os
from models.unet_model import build_unet

IMG_SIZE = 224

def load_data(folder):

    images = []
    masks = []

    for label in ["yes","no"]:
        path = os.path.join(folder,label)

        for file in os.listdir(path):

            img = cv2.imread(os.path.join(path,file))
            img = cv2.resize(img,(IMG_SIZE,IMG_SIZE))
            img = img/255.0
            images.append(img)

            if label=="yes":
                masks.append(np.ones((IMG_SIZE,IMG_SIZE,1)))
            else:
                masks.append(np.zeros((IMG_SIZE,IMG_SIZE,1)))

    return np.array(images),np.array(masks)

images,masks = load_data("dataset")

model = build_unet()

model.fit(
    images,
    masks,
    epochs=10,
    batch_size=8,
    validation_split=0.1
)

model.save("models/unet_model.h5")