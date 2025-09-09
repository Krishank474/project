from fastapi import FastAPI
from models.face_request import FaceRequest
from models.face_response import FaceResponse
from services.matcher import find_matches

app = FastAPI(title="Face Backend")

@app.post("/match", response_model=FaceResponse)
def match_faces(req: FaceRequest):
    return find_matches(req)

# run: uvicorn app:app --reload


