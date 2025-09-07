from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import base64, io
from PIL import Image
from app.services.celebrity_service import find_matches

router = APIRouter()

class MatchRequest(BaseModel):
    image_base64: str
    top_n: int = 5
    weight_face: float = 0.7

@router.post("/match")
async def match_celebrity(req: MatchRequest):
    try:
        img_data = base64.b64decode(req.image_base64)
        user_img = Image.open(io.BytesIO(img_data))
        results = find_matches(user_img, top_n=req.top_n, weight_face=req.weight_face)
        return {"matches": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
