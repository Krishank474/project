import os
import streamlit as st
from PIL import Image
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from keras_facenet import FaceNet

# --- CONFIGURATION ---

# Paths (update these to match your environment)
celeba_folder = "C:\Users\sudip\Downloads\celeba_dataset\img_160x160"                     # Folder containing CelebA images (e.g., 000001.jpg)
identity_file = "path/to/identity_CelebA.txt"                # File mapping image to identity ID
id_to_name_file = "path/to/id_to_name.txt"                   # File mapping identity ID to celebrity name

# --- Helper functions ---

def load_mappings(identity_file, id_to_name_file):
    image_to_id = {}
    with open(identity_file, 'r') as f:
        for line in f:
            img_name, id_ = line.strip().split()
            image_to_id[img_name] = id_
    
    id_to_name = {}
    with open(id_to_name_file, 'r') as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                id_, name = parts
                id_to_name[id_] = name
    
    image_to_name = {img: id_to_name.get(id_, "Unknown") for img, id_ in image_to_id.items()}
    return image_to_name

def preprocess_face(img: Image.Image):
    img = img.resize((160, 160))
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.array(img)

def get_face_embedding(embedder, img):
    img_array = preprocess_face(img)
    embedding = embedder.embeddings([img_array])[0]
    embedding = embedding / np.linalg.norm(embedding)
    return embedding

# --- Load Mappings and Data ---

st.title("Celebrity Look-Alike Finder")

@st.cache_data(show_spinner=True)
def load_celebrity_data():
    # Load image->name mapping
    image_to_name = load_mappings(identity_file, id_to_name_file)

    # Load image paths
    image_files = [f for f in os.listdir(celeba_folder) if f.lower().endswith('.jpg')]

    return image_files, image_to_name

image_files, image_to_name = load_celebrity_data()

# --- Load FaceNet Model ---

@st.cache_resource(show_spinner=True)
def load_facenet_embedder():
    return FaceNet()

embedder = load_facenet_embedder()

# --- Precompute celebrity embeddings (limited for demo) --

@st.cache_data(show_spinner=True)
def precompute_embeddings(image_files):
    celebrity_embeddings = []
    celebrity_images = []
    for img_file in image_files[:500]:  # limit to first 500 for speed; increase as needed
        img_path = os.path.join(celeba_folder, img_file)
        img = Image.open(img_path)
        emb = get_face_embedding(embedder, img)
        celebrity_embeddings.append(emb)
        celebrity_images.append(img_path)
    return np.array(celebrity_embeddings), celebrity_images

celebrity_embeddings, celebrity_images = precompute_embeddings(image_files)

# --- Streamlit UI ---

uploaded_file = st.file_uploader("Upload your photo", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    user_img = Image.open(uploaded_file)
    st.image(user_img, caption="Your Uploaded Photo", use_column_width=True)

    user_embedding = get_face_embedding(embedder, user_img).reshape(1, -1)
    similarities = cosine_similarity(user_embedding, celebrity_embeddings)
    best_match_idx = np.argmax(similarities)
    best_score = similarities[0, best_match_idx]

    best_match_img_path = celebrity_images[best_match_idx]
    best_match_img_name = os.path.basename(best_match_img_path)
    celebrity_name = image_to_name.get(best_match_img_name, "Unknown Celebrity")

    best_match_img = Image.open(best_match_img_path)
    st.image(best_match_img, caption=f"Matching Celebrity: {celebrity_name}", use_column_width=True)
    st.write(f"Similarity score: {best_score:.4f}")
else:
    st.write("Upload an image to find your celebrity look-alike.")

