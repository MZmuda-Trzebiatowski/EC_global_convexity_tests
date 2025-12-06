import pandas as pd
import matplotlib.pyplot as plt
import sys
import os
from scipy.stats import pearsonr

def process_file(csv_file):
    if not os.path.exists(csv_file):
        print(f"Error: File {csv_file} not found.")
        return

    print(f"Processing {csv_file}...")
    df = pd.read_csv(csv_file)
    
    # Filter out the Local Best row for the "Similarity to Local Best" columns
    # (The C++ code puts -1 in those columns for the best solution itself)
    df_local_valid = df[df['sim_nodes_local'] != -1]

    configs = [
        ("Sim to Global Best (Nodes)", 'obj', 'sim_nodes_global', df),
        ("Sim to Global Best (Edges)", 'obj', 'sim_edges_global', df),
        ("Sim to Batch Best (Nodes)", 'obj', 'sim_nodes_local', df_local_valid),
        ("Sim to Batch Best (Edges)", 'obj', 'sim_edges_local', df_local_valid),
        ("Avg Sim to Others (Nodes)", 'obj', 'avg_sim_nodes', df),
        ("Avg Sim to Others (Edges)", 'obj', 'avg_sim_edges', df),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f'Similarity Analysis: {os.path.basename(csv_file)}', fontsize=16)
    
    axes = axes.flatten()

    for i, (title, x_col, y_col, data) in enumerate(configs):
        ax = axes[i]
        
        x = data[x_col]
        y = data[y_col]

        ax.scatter(x, y, alpha=0.5, s=10, c='blue')

        corr, _ = pearsonr(x, y)
        
        ax.set_title(f"{title}\nCorrelation: {corr:.4f}")
        ax.set_xlabel("Objective Function Value")
        ax.set_ylabel("Similarity")
        ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    output_img = csv_file.replace('.csv', '_plots.png')
    plt.savefig(output_img)
    print(f"Saved plots to {output_img}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_similarity.py <data1.csv> <data2.csv> ...")
    else:
        for f in sys.argv[1:]:
            process_file(f)