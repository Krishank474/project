import os
import numpy as np
from PIL import Image
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
import tensorflow as tf

# ---------- CONFIG ----------
celeba_folder = r"C:\Users\sudip\Downloads\celeba_small\img1_160x160"
attr_model_path = r"C:\Users\sudip\Desktop\pull from github\project\python\efficientnet_finetune.keras"
npz_path = r"C:\Users\sudip\Desktop\pull from github\project\python\finetune_embeddings_with_attrs.npz"
img_size = (160, 160)

st.title("Celebrity Look-Alike Finder")

# ---------- LOAD MODELS ----------
@st.cache_resource
def load_models():
    model = tf.keras.models.load_model(attr_model_path, compile=False)
    return model

model = load_models()

# ---------- LOAD DATABASE ----------
@st.cache_resource
def load_db():
    data = np.load(npz_path, allow_pickle=True)
    celeb_embs = data["embeddings"]               # (N,512) FaceNet embeddings
    celeb_labels = data["labels"]                 # (N,40) attributes
    celeb_files = data["filenames"]               # filenames only
    return celeb_embs, celeb_labels, celeb_files

celeb_embs, celeb_labels, celeb_files = load_db()

# ---------- HELPERS ----------
def preprocess_face(img: Image.Image):
    return img.resize(img_size).convert("RGB")

def get_face_embedding(img: Image.Image):
    """Embedding for face similarity"""
    arr = np.array(preprocess_face(img)) / 255.0
    emb = model.predict(arr[np.newaxis], verbose=0)[0]
    emb = emb / np.linalg.norm(emb)  # normalize for cosine similarity
    return emb

def predict_attributes(img: Image.Image):
    """If your model outputs attributes separately you can use this; 
       here we threshold the same model output for attributes."""
    arr = np.array(preprocess_face(img)) / 255.0
    pred = model.predict(arr[np.newaxis], verbose=0)[0]
    # threshold at 0.5 for 0/1 attributes
    return (pred > 0.5).astype(np.int8)

# ---------- UI ----------
uploaded_file = st.file_uploader("Upload your photo", type=["jpg", "jpeg", "png"])
top_n = st.slider("How many top matches?", 1, 10, 5)

if uploaded_file:
    user_img = Image.open(uploaded_file)
    st.image(user_img, caption="Your Uploaded Photo", use_column_width=True)

    # user embedding
    u_emb = get_face_embedding(user_img).reshape(1, -1)

    # user attribute vector
    user_attrs = predict_attributes(user_img)

    # face similarity
    sim_face = cosine_similarity(u_emb, celeb_embs)[0]

    # pick top N
    top_idx = np.argsort(sim_face)[::-1][:top_n]

    st.subheader("Top Matches:")
    for rank, idx in enumerate(top_idx, start=1):
        score = sim_face[idx]
        fname = celeb_files[idx]  # '000845.jpg'
        img_path = os.path.join(celeba_folder, fname)
        match_img = Image.open(img_path)

        celeb_attr_vec = celeb_labels[idx]
        # count how many attributes match (user vs celeb)
        if celeb_attr_vec.shape == user_attrs.shape:
            attr_matches = int(np.sum(user_attrs == celeb_attr_vec))
        else:
            attr_matches = 0

        st.image(match_img,
                 caption=f"Match #{rank} – Score: {score:.3f} – Matching attributes: {attr_matches}/40",
                 use_column_width=True)
        st.write("Celebrity attribute vector:", celeb_attr_vec.tolist())
else:
    st.write("Upload your image to find your celebrity look-alike.")


