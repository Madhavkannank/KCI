from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.router import router

app = FastAPI(
    title="T8-P4 Infrastructure Defect Detection API",
    description="AI-Assisted Infrastructure Inspection & Severity Assessment Service (SIH 2026)",
    version="1.0.0"
)

import os

# Enable CORS for React + Vite Frontend (use explicit origins when credentials are enabled)
cors_origins_env = os.environ.get("KCI_CORS_ORIGINS", "")
cors_origins = [o.strip() for o in cors_origins_env.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins if cors_origins else ["*"],
    allow_credentials=bool(cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
