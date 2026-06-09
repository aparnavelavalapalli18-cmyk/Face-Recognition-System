import cv2
import os
import numpy as np

dataset_path = "dataset"

faces = []
labels = []

label_id = 0
label_names = {}

for folder in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder)

    if os.path.isdir(folder_path):
        label_names[label_id] = folder

        for image_name in os.listdir(folder_path):
            image_path = os.path.join(folder_path, image_name)

            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

            if img is not None:
                faces.append(img)
                labels.append(label_id)

        label_id += 1

recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.train(faces, np.array(labels))

recognizer.save("trainer.yml")

print("Training completed successfully!")