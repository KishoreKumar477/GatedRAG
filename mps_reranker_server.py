import torch
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import CrossEncoder
import uvicorn

device = "mps" if torch.backends.mps.is_available() else "cpu"
model = CrossEncoder("BAAI/bge-reranker-v2-m3", device=device, max_length=512, model_kwargs={"torch_dtype": "float16"})
# warm-up
model.predict([("warm up query", "policy text " * 300)] * 20)
app = FastAPI()

class RerankReq(BaseModel):
    query: str
    passages: list[str]
    top_k: int = 5

@app.post("/rerank")
def rerank(req: RerankReq):
    pairs = [(req.query, p) for p in req.passages]
    scores = model.predict(pairs).tolist()
    return {"scores": scores, "device": device}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
