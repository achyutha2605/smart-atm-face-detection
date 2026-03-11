import cv2
import os
import numpy as np
import pickle

dataset_path = "dataset"

recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []
label_map = {}
current_label = 0

for user in os.listdir(dataset_path):

    user_path = os.path.join(dataset_path, user)

    if not os.path.isdir(user_path):
        continue

    label_map[current_label] = user

    for image in os.listdir(user_path):

        img_path = os.path.join(user_path, image)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        faces.append(img)
        labels.append(current_label)

    current_label += 1

# IMPORTANT FIX
labels = np.array(labels, dtype=np.int32)

recognizer.train(faces, labels)

if not os.path.exists("trainer"):
    os.makedirs("trainer")

recognizer.save("trainer/trainer.yml")

with open("trainer/labels.pkl", "wb") as f:
    pickle.dump(label_map, f)

print("Training completed successfully!")
