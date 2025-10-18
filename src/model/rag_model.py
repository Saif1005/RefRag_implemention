from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer,AutoModelForCausalLM

import torch
import faiss 


class SimpleRag:
    def __init__(self):
        # Load the sentence transformer model for embeddings
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Load the tokenizer and language model for generation
        self.tokenizer = AutoTokenizer.from_pretrained('gpt2')
        self.generator = AutoModelForCausalLM.from_pretrained('gpt2')



    def retrieve(self , query , corpus , K = 2 ) : 
        corpus_sents = corpus.split(".")
        corpus_emb = self.embedder.encode(corpus_sents, convert_to_numpy=True)
        q_emb = self.embedder.encode([query])
        index = faiss.IndexFlatL2(corpus_emb.shape[1])
        index.add(corpus_emb)
        D, I = index.search(q_emb, K)
        return " ".join([corpus_sents[i] for i in I[0]])
        
      
    def generate(self, query, context):
        prompt = f"Question: {query}\nContexte: {context}\nRéponse:"
        inputs = self.tokenizer(prompt, return_tensors="pt")
        output = self.generator.generate(**inputs, max_new_tokens=60)
        return self.tokenizer.decode(output[0], skip_special_tokens=True)