# app/services/celebrity_service.py
import os, io, base64
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from keras_facenet import FaceNet
import tensorflow as tf

# ---------- CONFIG ----------
celeba_folder = r"C:\Users\sudip\Downloads\celeba_small\img1_160x160"
attr_csv = r"C:\Users\sudip\Downloads\celeba_small\list_attr_celeba.csv"
attr_model_path = r"C:\Users\sudip\Desktop\pull from github\project\python\0celeba_attr_model.h5"
img_size = (160, 160)

# Load once at startup
attr_model = tf.keras.models.load_model(attr_model_path, compile=False)
attrs_df = pd.read_csv(attr_csv)
attrs_df.iloc[:, 1:] = (attrs_df.iloc[:, 1:] == 1).astype(np.int8)
available_attrs = list(attrs_df.columns[1:])
embedder = FaceNet()

def preprocess_face(img: Image.Image):
    img = img.resize(img_size)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    return img

def get_face_embedding(img: Image.Image):
    preprocessed_img = preprocess_face(img)
    img_array = np.array(preprocessed_img).astype(np.uint8)
    emb = embedder.embeddings([img_array])[0]
    return emb / np.linalg.norm(emb)

def predict_attributes(img: Image.Image):
    arr = np.array(preprocess_face(img)) / 255.0
    pred = attr_model.predict(arr[np.newaxis], verbose=0)[0]
    return (pred > 0.5).astype(np.int8)

# Precompute celebrity database at startup
image_files = [f for f in os.listdir(celeba_folder) if f.lower().endswith('.jpg')]
embeddings, image_paths, attr_vectors = [], [], []
for img_file in image_files[:1000]:
    img_path = os.path.join(celeba_folder, img_file)
    img = Image.open(img_path)
    emb = get_face_embedding(img)
    embeddings.append(emb)
    image_paths.append(img_path)
    row = attrs_df[attrs_df.iloc[:, 0] == img_file]
    attr_vec = row.iloc[0, 1:].values if not row.empty else np.zeros(len(available_attrs))
    attr_vectors.append(attr_vec)
celebrity_embeddings = np.array(embeddings)
celebrity_images = image_paths
celebrity_attrs = np.array(attr_vectors, dtype=np.int8)

def find_matches(user_img: Image.Image, top_n=5, weight_face=0.7):
    user_embedding = get_face_embedding(user_img).reshape(1, -1)
    user_attrs_pred = predict_attributes(user_img)
    sim_scores = cosine_similarity(user_embedding, celebrity_embeddings)[0]
    attr_sim = np.sum(user_attrs_pred == celebrity_attrs, axis=1) / celebrity_attrs.shape[1]
    combined_score = weight_face * sim_scores + (1-weight_face) * attr_sim
    top_idxs = np.argsort(combined_score)[::-1][:top_n]

    results = []
    for idx in top_idxs:
        img_path = celebrity_images[idx]
        img = Image.open(img_path)
        buf = io.BytesIO()
        img.save(buf, format='JPEG')
        img_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        results.append({
            "filename": os.path.basename(img_path),
            "score": float(combined_score[idx]),
            "matched_image_base64": img_b64,
            "matching_attributes": int(np.sum(user_attrs_pred == celebrity_attrs[idx]))
        })
    return results
