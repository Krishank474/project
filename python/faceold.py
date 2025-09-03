import os
import streamlit as st
from PIL import Image
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from keras_facenet import FaceNet

# Initialize the FaceNet embedder once
embedder = FaceNet()

# Preprocess image: resize and convert to RGB
def preprocess_face(img: Image.Image):
    img = img.resize((160, 160))
    # Ensure 3 channels RGB
    if img.mode != 'RGB':
        img = img.convert('RGB')
    return img

# Get embedding for a single face image using keras-facenet
def get_face_embedding(img: Image.Image):
    preprocessed_img = preprocess_face(img)
    # Convert PIL Image to NumPy array in RGB format
    img_array = np.array(preprocessed_img)
    # Ensure data type is uint8 or float32 as expected by keras-facenet
    if img_array.dtype != np.uint8:
        img_array = img_array.astype(np.uint8)
    embedding = embedder.embeddings([img_array])[0]
    embedding = embedding / np.linalg.norm(embedding)
    return embedding


# Path to CelebA preprocessed images folder (160x160 aligned)
celeba_folder = "C:\\Users\\sudip\\Downloads\\celeba_dataset\\img_160x160"

image_files = [f for f in os.listdir(celeba_folder) if f.lower().endswith('.jpg')]

# Precompute embeddings for celeb images (limit for demo)
celebrity_embeddings = []
celebrity_images = []
for img_file in image_files[:100]:
    img_path = os.path.join(celeba_folder, img_file)
    img = Image.open(img_path)
    emb = get_face_embedding(img)
    celebrity_embeddings.append(emb)
    celebrity_images.append(img_path)

celebrity_embeddings = np.array(celebrity_embeddings)

# Streamlit UI
st.title("Celebrity Look-Alike Finder")

uploaded_file = st.file_uploader("Upload your photo", type=["jpg", "jpeg", "png"])
if uploaded_file:
    user_img = Image.open(uploaded_file)
    st.image(user_img, caption="Your Uploaded Photo", use_column_width=True)

    user_embedding = get_face_embedding(user_img).reshape(1, -1)

    similarities = cosine_similarity(user_embedding, celebrity_embeddings)
    best_match_idx = np.argmax(similarities)
    best_score = similarities[0, best_match_idx]

    st.write(f"Best match similarity score: {best_score:.4f}")

    best_match_img_path = celebrity_images[best_match_idx]
    best_match_img = Image.open(best_match_img_path)
    st.image(best_match_img, caption=f"Matching Celebrity (Score: {best_score:.4f})", use_column_width=True)
else:
    st.write("Upload your image to find your celebrity look-alike.")
