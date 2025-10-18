from fastapi import FastAPI
from pydantic import BaseModel
from src.data_fetcher.scrape_wikipedia import get_wikipedia_text
from src.evaluation.compare_metrics import evaluate_models

app = FastAPI(title="RAG vs ReFRAG API")

class Query(BaseModel):
    sujet: str
    question: str

@app.post("/compare/")
def compare_models(data: Query):
    context = get_wikipedia_text(data.sujet)
    results = evaluate_models(data.question, context)
    return results
