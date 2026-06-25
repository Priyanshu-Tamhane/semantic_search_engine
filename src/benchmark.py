"""Benchmark brute force vs FAISS index variants: latency, recall@k, memory."""

import json
import os
import time
import tracemalloc
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

EMBED_DIR = "embeddings"
INDEX_DIR = "index"
RESULTS_DIR = "results"
MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 10

QUERIES = [
    "how do neural networks learn",
    "stock market crash news",
    "climate change effects",
    "sports team wins championship",
    "new technology product launch",
    "election results announced",
    "company reports quarterly earnings",
    "scientific discovery in space",
    "global economic recession",
    "international diplomatic relations",
]

def load_embeddings():
    embeddings = np.load(f"{EMBED_DIR}/doc_embeddings.npy").astype("float32")
    with open(f"{EMBED_DIR}/doc_ids.json") as f:
        meta = json.load(f)
    return embeddings, meta["ids"], meta["texts"]

def build_index(index_type, embeddings, dim, nlist=100):
    if index_type == "flat":
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
    elif index_type == "ivf":
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer,dim,nlist,faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings)
        index.add(embeddings)
    elif index_type == "hnsw":
        index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        index.add(embeddings)
    else :
        raise ValueError(index_type)
    return index

def brute_force_search(embeddings, query_vec, top_k):
    scores = embeddings @ query_vec
    top_idx = np.argsort(scores)[::-1][:top_k]
    return top_idx, scores[top_idx]

def measure_memory(build_fn):
    tracemalloc.start()
    result = build_fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, peak / (1024*1024)


def run_benchmark():
    os.makedirs(RESULTS_DIR,exist_ok=True)
    embeddings, ids, texts = load_embeddings()
    dim = embeddings.shape[1]
    
    model = SentenceTransformer(MODEL_NAME)
    
    query_vecs = model.encode(QUERIES, normalize_embeddings=True).astype("float32")
    
    # ground truth = brute force results, used to compute recall for approximate methods
    ground_truth = []
    for qv in query_vecs:
        idx , _ = brute_force_search(embeddings, qv, TOP_K)
        ground_truth.append(set(idx.tolist()))
    
    methods = {}
    
    # brute force timing (no index to build, memory measured per-search)
    bf_latencies = []
    for qv in query_vecs:
        start = time.perf_counter()
        brute_force_search(embeddings, qv, TOP_K)
        bf_latencies.append(time.perf_counter() - start)
    methods["bruteforce"] = {
        "latencies": bf_latencies,
        "recall": 1.0,  # ground truth itself
        "build_memory_mb": embeddings.nbytes / (1024 * 1024),  # raw matrix held in RAM
    }
    
    # faiss variants
    for index_type in ["flat", "ivf", "hnsw"]:
        index, build_mem = measure_memory(lambda: build_index(index_type, embeddings, dim))
        latencies = []
        recalls = []
        
        for qv, gt in zip(query_vecs, ground_truth):
            start = time.perf_counter()
            scores, idx = index.search(qv.reshape(1, -1), TOP_K)
            latencies.append(time.perf_counter() - start)
 
            retrieved = set(i for i in idx[0] if i != -1)
            recalls.append(len(retrieved & gt) / len(gt))
        methods[index_type] = {
            "latencies": latencies,
            "recall": float(np.mean(recalls)),
            "build_memory_mb": build_mem,
        }
        
    rows = []
    for name, data in methods.items():
        lat_ms = np.array(data["latencies"]) * 1000
        rows.append({
            "method": name,
            "mean_latency_ms": round(float(np.mean(lat_ms)), 4),
            "p95_latency_ms": round(float(np.percentile(lat_ms, 95)), 4),
            "recall_at_10": round(data["recall"], 4),
            "memory_mb": round(data["build_memory_mb"], 4),
        })
    df = pd.DataFrame(rows)
    df.to_csv(f"{RESULTS_DIR}/benchmark_results.csv", index=False)
    print(df.to_string(index=False))
    return df
    

if __name__ == "__main__":
    run_benchmark()