# src/models/refrag_fusion.py
import torch
from torch import nn
from transformers import (
    AutoTokenizer, AutoModel, AutoModelForCausalLM, pipeline
)

class ReFRAGFusion(nn.Module):
    """
    ReFRAG (Latent Fusion + Self-Verification):
      - Encode question & contexte (Roberta)
      - Fusion latente via attention softmax(q @ d^T)
      - Projection alignée vers l'espace du décodeur (GPT-2)
      - Génération contrôlée
      - Vérification NLI (MNLI). Si échec: re-génération / fallback optionnel
    """
    def __init__(self,
                 enc_model="roberta-base",
                 dec_model="gpt2",
                 verifier_model="facebook/bart-large-mnli",  # ou "valhalla/distilbart-mnli-12-3"
                 device=None):
        super().__init__()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Encoder (Retriever latent space)
        self.enc_tok = AutoTokenizer.from_pretrained(enc_model)
        self.encoder = AutoModel.from_pretrained(enc_model).to(self.device)

        # Decoder (Generator)
        self.dec_tok = AutoTokenizer.from_pretrained(dec_model)
        self.decoder = AutoModelForCausalLM.from_pretrained(dec_model).to(self.device)

        # Projection: aligner latent enc -> latent dec (stabilisée)
        d_enc = self.encoder.config.hidden_size
        d_dec = self.decoder.config.n_embd
        self.proj = nn.Sequential(
            nn.LayerNorm(d_enc),
            nn.Linear(d_enc, d_dec),
            nn.Tanh()
        ).to(self.device)

        # Vérificateur NLI (Self-Verification)
        # NB: met .to(self.device) implicite via pipeline
        self.verifier = pipeline(
            "text-classification",
            model=verifier_model,
            device=0 if self.device == "cuda" else -1
        )

        # Pour GPT-2 : fixer pad_token_id si absent
        if self.dec_tok.pad_token_id is None:
            self.dec_tok.pad_token = self.dec_tok.eos_token

    @torch.no_grad()
    def _encode_text(self, text: str) -> torch.Tensor:
        toks = self.enc_tok(
            text, return_tensors='pt',
            truncation=True, padding=True
        ).to(self.device)
        # mean pooling des last_hidden_state (RobertaModel)
        enc = self.encoder(**toks).last_hidden_state.mean(1)  # (1, d_enc)
        return enc  # (1, d_enc)

    @torch.no_grad()
    def _latent_fusion(self, q_emb: torch.Tensor, d_emb: torch.Tensor) -> torch.Tensor:
        """
        Attention scalaire entre q_emb (1, d) et d_emb (1, d).
        Si tu veux multi-chunks: empile d_emb en (L, d) et applique softmax(q @ D^T).
        """
        # Ici: simple dot-product → poids (1,1)
        # Extensible: si d_emb est (L, d), fais softmax(q_emb @ d_emb.T) -> (1, L) puis sum.
        attn = torch.softmax(q_emb @ d_emb.T, dim=-1)          # (1,1) ou (1,L)
        fused = attn @ d_emb                                   # (1,d_enc)
        return fused

    @torch.no_grad()
    def _build_inputs_embeds(self, question: str, fused_context: torch.Tensor) -> torch.Tensor:
        q_toks = self.dec_tok(question, return_tensors='pt').to(self.device)
        q_emb_dec = self.decoder.transformer.wte(q_toks["input_ids"])  # (1, Tq, d_dec)
        ctx_proj = self.proj(fused_context)                             # (1, d_dec)
        ctx_proj = ctx_proj.unsqueeze(1)                                # (1, 1, d_dec)
        full = torch.cat([q_emb_dec, ctx_proj], dim=1)                  # (1, Tq+1, d_dec)
        return full

    @torch.no_grad()
    def generate_once(self, question: str, context: str, max_new_tokens=80):
        q_emb = self._encode_text(question)      # (1, d_enc)
        d_emb = self._encode_text(context)       # (1, d_enc)
        fused = self._latent_fusion(q_emb, d_emb)  # (1, d_enc)
        full = self._build_inputs_embeds(question, fused)

        out = self.decoder.generate(
            inputs_embeds=full,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=self.dec_tok.pad_token_id,
            eos_token_id=self.dec_tok.eos_token_id
        )
        return self.dec_tok.decode(out[0], skip_special_tokens=True)

    @torch.no_grad()
    def verify(self, answer: str, context: str):
        res = self.verifier({"premise": context, "hypothesis": answer})
        label = res[0]["label"]        # "ENTAILMENT" | "NEUTRAL" | "CONTRADICTION"
        score = float(res[0]["score"]) # [0,1]
        return label, score

    @torch.no_grad()
    def ask(self, question: str, context: str,
            max_new_tokens=80, verify_threshold=0.65, max_attempts=2,
            fallback_rag_fn=None):
        """
        - Génère une réponse
        - Vérifie NLI; si < seuil, retente une fois avec sampling + fort
        - Si toujours < seuil et fallback_rag_fn fourni → fallback RAG
        """
        best = None
        for attempt in range(1, max_attempts + 1):
            ans = self.generate_once(question, context, max_new_tokens=max_new_tokens)
            label, score = self.verify(ans, context)
            if (best is None) or (score > best["score"]):
                best = {"answer": ans, "label": label, "score": score, "attempt": attempt}
            if label == "ENTAILMENT" and score >= verify_threshold:
                break  # bonne réponse

        # Fallback optionnel si la vérif échoue
        if best["score"] < verify_threshold and fallback_rag_fn is not None:
            rag_ans = fallback_rag_fn(question, context)
            label, score = self.verify(rag_ans, context)
            if score > best["score"]:
                best = {"answer": rag_ans, "label": label, "score": score, "attempt": "fallback_rag"}

        return best  # dict: answer, label, score, attempt
