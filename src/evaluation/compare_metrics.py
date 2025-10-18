# src/evaluation/compare_metrics.py
import time
from sentence_transformers import SentenceTransformer, util
from src.model.rag_model import SimpleRag
from src.model.refrag_model import ReFRAGFusion

def cosine_similarity(a: str, b: str) -> float:
    emb = SentenceTransformer("all-MiniLM-L6-v2")
    ea, eb = emb.encode(a), emb.encode(b)
    return float(util.cos_sim(ea, eb))

def evaluate_models(question, context):
    rag = SimpleRag()
    refrag = ReFRAGFusion()

    # --- RAG ---
    t0 = time.time()
    ctx_rag = rag.retrieve(question, context)
    ans_rag = rag.generate(question, ctx_rag)
    t_rag = time.time() - t0

    # --- ReFRAG (fusion + vérif + fallback RAG) ---
    t1 = time.time()
    def _fallback_rag(q, c):
        c2 = rag.retrieve(q, c)
        return rag.generate(q, c2)
    best = refrag.ask(question, context, verify_threshold=0.65, max_attempts=2, fallback_rag_fn=_fallback_rag)
    ans_refrag = best["answer"]
    t_refrag = time.time() - t1

    sim_rag = cosine_similarity(ans_rag, context)
    sim_refrag = cosine_similarity(ans_refrag, context)
    gain = round(t_rag / t_refrag, 2)

    return {
        "RAG": {"time": t_rag, "similarity": sim_rag, "answer": ans_rag},
        "ReFRAG": {
            "time": t_refrag,
            "similarity": sim_refrag,
            "answer": ans_refrag,
            "verification": {"label": best["label"], "score": best["score"], "attempt": best["attempt"]}
        },
        "Acceleration": gain
    }
