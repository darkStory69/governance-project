from fastapi import FastAPI
from app.governance_drift import router as drift_router

app = FastAPI(
    title="Governance Drift Detection API",
    version="1.0.0",
    description="Detects governance drift using window embeddings + LLM analysis."
)

# Register router
app.include_router(drift_router, prefix="/drift", tags=["Governance Drift"])

@app.get("/")
def root():
    return {
        "message": "Governance Drift Agent is running!",
        "routes": ["/drift/invoke_window"]
    }
