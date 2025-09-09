from pydantic import BaseModel

class FaceRequest(BaseModel):
    image_base64: str
    top_n: int = 5
    weight_face: float = 0.7
