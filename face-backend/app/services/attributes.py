import os
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf

from services.embeddings import preprocess_face

# paths (adjust to your machine)
CELEBA_FOLDER = "data/img_align_celeba"
ATTR_CSV = "data/list_attr_celeba.csv"
ATTR_MODEL_PATH = "ml_models/celeba_attr_model.h5"

# load attribute model and csv once
attr_model = tf.keras.models.load_model(ATTR_MODEL_PATH, compile=False)
attrs_df = pd.read_csv(ATTR_CSV)
attrs_df.iloc[:, 1:] = (attrs_df.iloc[:, 1:] == 1).astype(np.int8)
available_attrs = list(attrs_df.columns[1:])

def predict_attributes(img: Image.Image):
    arr = np.array(preprocess_face(img)) / 255.0
    pred = attr_model.predict(arr[np.newaxis], verbose=0)[0]
    return (pred > 0.5).astype(np.int8)

# build celeb embeddings/attributes (lazy)
celebrity_embeddings = np.empty((0,512))
celebrity_attrs = np.empty((0,len(available_attrs)), dtype=np.int8)
celebrity_images = []

# you can precompute these at startup in matcher.py
