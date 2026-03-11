import numpy as np
import os
import cv2
from mtcnn import MTCNN
from keras_facenet import FaceNet
import pickle

embedder = FaceNet()
detector = MTCNN()

database = {}

for person in os.listdir("dataset"):
    embeddings = []

    for img_name in os.listdir(f"dataset/{person}"):
        img = cv2.imread(f"dataset/{person}/{img_name}")
        faces = detector.detect_faces(img)

        if faces:
            x,y,w,h = faces[0]['box']
            face = img[y:y+h, x:x+w]
            face = cv2.resize(face, (160,160))
            embedding = embedder.embeddings([face])[0]
            embeddings.append(embedding)

    database[person] = np.mean(embeddings, axis=0)

with open("embeddings/database.pkl", "wb") as f:
    pickle.dump(database, f)

print("Embeddings generated successfully")
