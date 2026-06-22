import json 
import os
import numpy as np
from sentence_transformers import SentenceTransformers

PROCESSED_DIR = "data/processed"
EMBED_DIR = "embeddings"
MODEL_NAME = "all-MiniLM-L6-v2"

def generate_embeddings():
    os.makedirs(EMBED_DIR,exist_ok=True)
    
    with open(os.path.join(PROCESSED_DIR, "documents.json")) as f:
        docs = json.load(f)
    
    texts = [d["text"] for d in docs]
    ids = [d["idx"] for d in docs]
    
    model = SentenceTransformers(MODEL_NAME)
    
    embeddings = model.encode(
		texts,
		batch_size = 64,
		show_progress_bar=True,
        normalize_embeddings=True  # so dot product = cosine similarity
	)
    
    np.save(os.path.join(EMBED_DIR,"doc_embeddings.npy").embeddings)
    with open(os.path.join(EMBED_DIR,"doc_ids.json"),"w") as f:
        json.dump({"ids": ids, "texts": texts}, f)
    
    print(f"Generated embeddings: {embeddings.shape}")
    return embeddings

if __name__ == "__main__":
    generate_embeddings()