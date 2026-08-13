from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from rag_engine import AgriRAGEngine

app = FastAPI(
    title="ALO Domain Knowledge RAG Advisory API",
    description="Retrieval-Augmented Generation Engine for Poultry & Crop Advisory"
)

# Initialize RAG Service
rag_service = AgriRAGEngine()

class QueryRequest(BaseModel):
    query: str = Field(..., example="How do I handle summer heat stress in broiler chickens?")

@app.get("/")
def root():
    return {
        "status": "online",
        "service": "ALO RAG Advisory API",
        "vector_store": "FAISS Index"
    }

@app.post("/query-alo")
def query_alo_agent(payload: QueryRequest):
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    
    try:
        response = rag_service.generate_advisory(payload.query)
        return {
            "status": "success",
            "data": response
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG Retrieval Error: {str(e)}")