import json
import os
from datasets import load_dataset

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
N_DOCS = 10000

def load_and_save(n_docs = N_DOCS):
    os.makedirs(RAW_DIR,exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    
    dataset = load_dataset("ag_news",split="train")
    dataset = dataset.select(range(n_docs))
    
    docs = []
    for i,row in enumerate(dataset):
        docs.append({
			"idx": i,
			"text":row["text"].strip(),
			"label":row["label"]
		})
        
    out_path = os.path.join(PROCESSED_DIR, "documents.json")
    with open(out_path, "w") as f:
        json.dump(docs, f)
        
    print(f"Saved {len(docs)} documents to {out_path}")
    return docs

if __name__ == "__main__":
    load_and_save()