import json
import numpy as np
from sentence_transformers import SentenceTransformer

EMBED_DIR = "embeddings"
MODEL_NAME = "all-MiniLM-L6-v2"

class BruteForceSearch:
    def __init__(self):
        self.embeddings = np.load(f"{EMBED_DIR}/doc_embeddings.npy")
        with open(f"{EMBED_DIR}/doc_ids.json") as f:
            meta = json.load(f)
        self.ids = meta["ids"]
        self.texts = meta["texts"]
        self.model = SentenceTransformer(MODEL_NAME)
        
    def search(self,query,top_k=5):
        query_vec = self.model.encode([query], normalize_embeddings=True)[0]
        scores= self.embeddings @ query_vec
        top_idx = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_idx:
            results.append({
                "id": self.ids[idx],
                "text": self.texts[idx],
                "score": float(scores[idx])
            })
        return results
    
if __name__ == "__main__":
    searcher = BruteForceSearch()
    query = "how do neural networks learn"
    results = searcher.search(query, top_k=5)
    print(f"Query: {query}\n")
    for r in results:
        print(f"[{r['score']:.4f}] {r['text'][:100]}")