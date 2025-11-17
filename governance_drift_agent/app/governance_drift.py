from fastapi import APIRouter, Body
from app.embed import get_embedding
from app.vectorstore import FaissStore
from app.common import call_chat_model
import numpy as np, datetime, json

router = APIRouter()

@router.post("/invoke_window")
async def invoke_window(process_name: str = Body(...), window_text: str = Body(...)):
    v = get_embedding(window_text)

    baseline_vec = np.random.rand(len(v))
    def cos(a,b): return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
    sim = cos(v, baseline_vec)
    drift_score = 1.0 - sim

    if drift_score > 0.25:
        system = "You are Governance Drift Sentinel. Return JSON only."
        user = f"Process: {process_name}\nEvidence:\n{window_text[:2000]}"
        out = call_chat_model(system, user)
        return {"drift_score": drift_score, "alert": True, "analysis": out}
    else:
        return {"drift_score": drift_score, "alert": False, "analysis": "No drift detected"}