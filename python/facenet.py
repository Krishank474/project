import tensorflow as tf
import keras
import numpy as np
from mtcnn import MTCNN
from PIL import Image
from numpy import asarray
from sklearn.metrics.pairwise import cosine_similarity
import keras
from tf.keras.models import load_model

# Enable unsafe deserialization once before loading model
keras.config.enable_unsafe_deserialization()

def load_facenet():
    model = load_model(r"C:\Users\sudip\Desktop\pull from github\project\python\facenet_keras.h5")
    return model

def extract_face(image_path, required_size=(160, 160)):
    image = Image.open(image_path).convert('RGB')
    pixels = asarray(image)
    detector = MTCNN()
    results = detector.detect_faces(pixels)
    if len(results) == 0:
        raise ValueError(f"No face detected in {image_path}")
    x1, y1, width, height = results[0]['box']
    x1, y1 = abs(x1), abs(y1)
    x2, y2 = x1 + width, y1 + height
    face = pixels[y1:y2, x1:x2]
    image = Image.fromarray(face).resize(required_size)
    return asarray(image)

def preprocess_face(face_pixels):
    face_pixels = face_pixels.astype('float32')
    mean, std = face_pixels.mean(), face_pixels.std()
    return (face_pixels - mean) / std

def get_embedding(model, face_pixels):
    face_pixels = np.expand_dims(preprocess_face(face_pixels), axis=0)
    embedding = model.predict(face_pixels)
    return embedding[0]

def find_similarity(emb1, emb2):
    emb1 = emb1.reshape(1, -1)
    emb2 = emb2.reshape(1, -1)
    return cosine_similarity(emb1, emb2)[0][0]

if __name__ == "__main__":
    model = load_facenet()

    face1 = extract_face('user_face.jpg')
    emb1 = get_embedding(model, face1)

    face2 = extract_face('celebrity_face.jpg')
    emb2 = get_embedding(model, face2)

    similarity = find_similarity(emb1, emb2)
    print(f"Similarity between images: {similarity:.4f}")

