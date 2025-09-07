from fastapi import FastAPI
from app.routes import celebrity_routes

app = FastAPI()

app.include_router(celebrity_routes.router, prefix="/api/celebrity", tags=["celebrity"])

@app.get("/")
def root():
    return {"message": "FastAPI Celebrity API running 🚀"}


