import base64, io, os
import numpy as np
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity

from models.face_response import FaceResponse, MatchResult
from services.embeddings import get_face_embedding
from services.attributes import predict_attributes, attrs_df, available_attrs

# load your celeb database once at startup:
CELEBA_FOLDER = "data/img_align_celeba"
image_files = [f for f in os.listdir(CELEBA_FOLDER) if f.lower().endswith('.jpg')][:100]

celebrity_embeddings = []
celebrity_attrs = []
celebrity_images = []

for img_file in image_files:
    img_path = os.path.join(CELEBA_FOLDER, img_file)
    img = Image.open(img_path)
    emb = get_face_embedding(img)
    celebrity_embeddings.append(emb)
    celebrity_images.append(img_path)

    row = attrs_df[attrs_df.iloc[:, 0] == img_file]
    if not row.empty:
        attr_vec = row.iloc[0, 1:].values
    else:
        attr_vec = np.zeros(len(available_attrs))
    celebrity_attrs.append(attr_vec)

celebrity_embeddings = np.array(celebrity_embeddings)
celebrity_attrs = np.array(celebrity_attrs, dtype=np.int8)

def find_matches(req):
    # decode incoming base64
    image_bytes = base64.b64decode(req.image_base64)
    user_img = Image.open(io.BytesIO(image_bytes))

    user_emb = get_face_embedding(user_img).reshape(1,-1)
    user_attrs_pred = predict_attributes(user_img)

    sim_scores = cosine_similarity(user_emb, celebrity_embeddings)[0]
    attr_sim = np.sum(user_attrs_pred == celebrity_attrs, axis=1) / celebrity_attrs.shape[1]
    combined_score = req.weight_face*sim_scores + (1-req.weight_face)*attr_sim

    top_idxs = np.argsort(combined_score)[::-1][:req.top_n]

    matches = []
    for idx in top_idxs:
        img_path = celebrity_images[idx]
        with open(img_path, "rb") as f:
            img_bytes = f.read()
        matches.append(MatchResult(
            filename=os.path.basename(img_path),
            score=float(combined_score[idx]),
            image_base64=base64.b64encode(img_bytes).decode('utf-8')
        ))

    return FaceResponse(matches=matches)
