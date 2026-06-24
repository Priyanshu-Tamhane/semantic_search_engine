from fastapi import FastAPI, Query
from search_bruteforce import BruteForceSearch
from search_faiss import FaissSearch
 
app = FastAPI(title="Semantic Search Engine")

brute_searcher = BruteForceSearch()
faiss_searcher = FaissSearch(index_type="flat")

@app.get("/search")
def search(q:str = Query(...,description = "search query"),
           top_k:int = 5,
           method:str = Query("faiss",enum=["faiss", "bruteforce"])):
    if method == "bruteforce":
        results = brute_searcher.search(q, top_k=top_k)
    else:
        results = faiss_searcher.search(q, top_k=top_k)
 
    return {"query": q, "method": method, "results": results}

@app.get("/health")
def health():
    return {"status": "ok"}