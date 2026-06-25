Semantic Search Engine using Embeddings

A search engine that retrieves documents by meaning, not keyword overlap.
Example: querying "how do neural networks learn" surfaces documents about
backpropagation and weight updates, even with no shared keywords.

Architecture

            							Documents 
											↓
 								Embedding Model (Sentence-Transformers) 
											↓
										Vector Store
          									↓ 
		  						Similarity Search (Brute Force / FAISS) 
											↓
										Top-K Results
          									↓ 
		  								FastAPI endpoint

Tech Stack
Python, Sentence-Transformers, FAISS, NumPy, FastAPI

Project Structure
src/
├── data_loader.py        # loads + saves 10k+ docs (AG News)
├── embedder.py           # generates + saves sentence embeddings
├── search_bruteforce.py  # numpy cosine similarity search
├── search_faiss.py       # FAISS index (flat / ivf / hnsw) + search
├── api.py                # FastAPI /search endpoint, both methods
├── benchmark.py          # latency / recall@10 / memory comparison
└── plot_results.py       # generates comparison chart
results/
├── benchmark_results.csv
└── benchmark_plot.png


Setup
pip install -r requirements.txt
python src/data_loader.py
python src/embedder.py
python src/benchmark.py
python src/plot_results.py

Run API
cd src
uvicorn api:app --reload
# GET /search?q=how do neural networks learn&method=faiss&top_k=5



Benchmark Methodology

10 representative queries run against brute-force (ground truth) and three
FAISS index types: flat (exact), ivf (clustered/approximate), hnsw
(graph-based/approximate).
Latency: mean + p95 query time per method.
Recall@10: overlap between each method's top-10 results and brute-force's
top-10 (ground truth), since FAISS approximate indexes trade exactness for speed.
Memory: peak RAM during index build, measured with tracemalloc.


Results

See results/benchmark_results.csv and results/benchmark_plot.png.





Key Takeaway

Brute force is exact but scales linearly with corpus size. FAISS trades a small
amount of recall for significantly lower query latency at scale — the core
tradeoff behind production-grade vector search systems.


all-MiniLM-L6-v2 is a very good choice for a semantic search project, especially if you're building it for learning, portfolio projects, or medium-scale production systems.
Why it's good

✅ Fast

Only 6 transformer layers
Small model (~22M parameters)
Runs comfortably on CPU

✅ Good semantic understanding

Captures meaning rather than exact keywords
Works well for semantic search, clustering, and document retrieval

✅ Small embeddings

Produces 384-dimensional vectors
Lower memory usage in FAISS
Faster indexing and search than larger models

✅ Battle-tested

One of the most widely used sentence embedding models
Commonly used in tutorials, RAG systems, and semantic search applications