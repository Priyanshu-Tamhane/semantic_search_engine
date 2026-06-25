"""Plot benchmark results: latency, recall, memory comparison."""
import pandas as pd
import matplotlib.pyplot as plt
 
RESULTS_DIR = "results"

def plot_results():
    df = pd.read_csv(f"{RESULTS_DIR}/benchmark_results.csv")
 
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
 
    axes[0].bar(df["method"], df["mean_latency_ms"])
    axes[0].set_title("Mean Query Latency (ms)")
    axes[0].set_ylabel("ms")
 
    axes[1].bar(df["method"], df["recall_at_10"])
    axes[1].set_title("Recall@10")
    axes[1].set_ylim(0, 1.1)
 
    axes[2].bar(df["method"], df["memory_mb"])
    axes[2].set_title("Memory Usage (MB)")
    axes[2].set_ylabel("MB")
 
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/benchmark_plot.png", dpi=150)
    print(f"Saved plot to {RESULTS_DIR}/benchmark_plot.png")
    
if __name__ == "__main__":
    plot_results()