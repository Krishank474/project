import numpy as np
from PIL import Image
from keras_facenet import FaceNet

embedder = FaceNet()
IMG_SIZE = (160, 160)

def preprocess_face(img: Image.Image):
    img = img.resize(IMG_SIZE)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    return img

def get_face_embedding(img: Image.Image):
    preprocessed_img = preprocess_face(img)
    img_array = np.array(preprocessed_img)
    if img_array.dtype != np.uint8:
        img_array = img_array.astype(np.uint8)
    embedding = embedder.embeddings([img_array])[0]
    embedding = embedding / np.linalg.norm(embedding)
    return embedding
