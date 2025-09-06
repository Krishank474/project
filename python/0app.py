import os
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from keras_facenet import FaceNet
import tensorflow as tf

# ---------- CONFIG ----------
celeba_folder = r"C:\Users\sudip\Downloads\celeba_small\img1_160x160"
attr_csv = r"C:\Users\sudip\Downloads\celeba_small\list_attr_celeba.csv"
attr_model_path = r"C:\Users\sudip\Desktop\pull from github\project\python\0celeba_attr_model.h5"
img_size = (160, 160)

# ---------- LOAD MODELS & METADATA ----------
st.title("Celebrity Look-Alike Finder (Face + Attributes)")

@st.cache_resource
def load_models_and_data():
    # attribute model
    attr_model = tf.keras.models.load_model(attr_model_path, compile=False)

    # attributes CSV
    attrs_df = pd.read_csv(attr_csv)
    attrs_df.iloc[:, 1:] = (attrs_df.iloc[:, 1:] == 1).astype(np.int8)
    available_attrs = list(attrs_df.columns[1:])  # skip image_id

    return attr_model, attrs_df, available_attrs

attr_model, attrs_df, available_attrs = load_models_and_data()

# FaceNet embedder
embedder = FaceNet()

def preprocess_face(img: Image.Image):
    img = img.resize(img_size)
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

def predict_attributes(img: Image.Image):
    """Return 0/1 attribute vector for uploaded face"""
    arr = np.array(preprocess_face(img)) / 255.0
    pred = attr_model.predict(arr[np.newaxis], verbose=0)[0]
    return (pred > 0.5).astype(np.int8)

@st.cache_resource
def build_celebrity_db(limit=None):
    image_files = [f for f in os.listdir(celeba_folder) if f.lower().endswith('.jpg')]
    if limit:
        image_files = image_files[:limit]

    embeddings = []
    image_paths = []
    attr_vectors = []

    for img_file in image_files:
        img_path = os.path.join(celeba_folder, img_file)
        img = Image.open(img_path)
        emb = get_face_embedding(img)
        embeddings.append(emb)
        image_paths.append(img_path)

        row = attrs_df[attrs_df.iloc[:, 0] == img_file]
        if not row.empty:
            attr_vec = row.iloc[0, 1:].values
        else:
            attr_vec = np.zeros(len(available_attrs))
        attr_vectors.append(attr_vec)

    return np.array(embeddings), image_paths, np.array(attr_vectors, dtype=np.int8)

celebrity_embeddings, celebrity_images, celebrity_attrs = build_celebrity_db(limit=1000)

# ---------- STREAMLIT UI ----------
uploaded_file = st.file_uploader("Upload your photo", type=["jpg", "jpeg", "png"])
top_n = st.slider("How many top matches?", min_value=1, max_value=10, value=5)
weight_face = st.slider("Weight of Face Similarity", 0.0, 1.0, 0.7)
weight_attr = 1.0 - weight_face

if uploaded_file:
    user_img = Image.open(uploaded_file)
    st.image(user_img, caption="Your Uploaded Photo", use_column_width=True)

    # user face embedding
    user_embedding = get_face_embedding(user_img).reshape(1, -1)

    # user attribute prediction
    user_attrs_pred = predict_attributes(user_img)

    # face similarity
    sim_scores = cosine_similarity(user_embedding, celebrity_embeddings)[0]

    # attribute similarity (Hamming match fraction)
    attr_sim = np.sum(user_attrs_pred == celebrity_attrs, axis=1) / celebrity_attrs.shape[1]

    # combined score
    combined_score = weight_face * sim_scores + weight_attr * attr_sim

    # top N matches
    top_idxs = np.argsort(combined_score)[::-1][:top_n]

    st.subheader("Top Matches:")
    for rank, idx in enumerate(top_idxs):
        score = combined_score[idx]
        img_path = celebrity_images[idx]
        img = Image.open(img_path)
        filename = os.path.basename(img_path)
        best_attr_row = attrs_df[attrs_df.iloc[:, 0] == filename]

        st.image(img,
                 caption=f"Match #{rank+1} ({filename})\nCombined Score: {score:.4f}",
                 use_column_width=True)
        st.write("Matching attributes (count of same attributes):",
                 np.sum(user_attrs_pred == celebrity_attrs[idx]))
        st.dataframe(best_attr_row)
else:
    st.write("Upload your image to find your celebrity look-alike.")
