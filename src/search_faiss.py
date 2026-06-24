import json
import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformers

EMBED_DIR = "embeddings"
INDEX_DIR = "index"
MODEL_NAME = "all-MiniLM-L6-v2"

class FaissSearch:
    def __init__(self,index_type = "flat",nlist=100):
        self.embeddings = np.load(f"{EMBED_DIR}/doc_embeddings.npy").astype("float32")
        with open(f"{EMBED_DIR}/doc_ids.json") as f:
            meta = json.load(f)
            
        self.ids = meta["ids"]
        self.texts = meta["texts"]
        self.model = SentenceTransformers(MODEL_NAME)
        self.index_type = index_type
        self.dim = self.embeddings.shape[1]
        self.index = self._build_index(nlist)
    
    
    def _build_index(self,nlist):
        os.makedirs(INDEX_DIR, exist_ok=True)
        path = f"{INDEX_DIR}/faiss_{self.index_type}.bin"
        if os.path.exists(path):
            return faiss.read_index(path)
        
        if self.index_type == "flat":
            index = faiss.IndexFlatIP(self.dim)
        elif self.index_type == "ivf":
            quantizer = faiss.IndexFlatIP(self.dim)
            index = faiss.IndexIVFFlat(quantizer, self.dim,nlist,faiss.METRIC_INNER_PRODUCT)
            
            index.train(self.embeddings)
        elif self.index_type == "hnsw":
            index = faiss.IndexHNSWFlat(self.dim, 32, faiss.METRIC_INNER_PRODUCT) #HNSW = Hierarchical Navigable Small World
        else:
            raise ValueError(f"Unknown index_type: {self.index_type}")
        
        index.add(self.embeddings)
        faiss.write_index(index, path)
        return index
    
    def search(self,query,top_k = 5):
        query_vec = self.model.encode([query],normalize_embeddings= True).astype("float32")
        scores, indices = self.index.search(query_vec, top_k)
        
        results = []
        for idx, score in zip(indices[0],scores[0]):
            if idx == -1:
                continue
            results.append({
                "id" : self.ids[idx],
                "text": self.texts[idx],
                "score": float(score)
            })
        return results
        
if __name__ == "__main__":
    searcher = FaissSearch(index_type="flat")
    query = "how do neural networks learn"
    results = searcher.search(query, top_k=5)
    
    print(f"Query: {query}\n")
    for r in results:
        print(f"[{r['score']:.4f}] {r['text'][:100]}")