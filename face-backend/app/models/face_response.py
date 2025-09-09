from pydantic import BaseModel
from typing import List

class MatchResult(BaseModel):
    filename: str
    score: float
    image_base64: str  # base64 encoded celebrity image

class FaceResponse(BaseModel):
    matches: List[MatchResult]
