# A Song of Ice and Fire – Complex Network Analysis

Graph-based analysis of character interactions across the five books of George R.R. Martin's *A Song of Ice and Fire* series.

## Project Structure
- `01_network_centrality.py` – Basic graph properties, adjacency/incidence matrices, and centrality metrics (Degree, Closeness, Betweenness).
- `02_topology_and_resilience.py` – Network density, diameter, shortest paths, PageRank, cliques, and structural bottlenecks (hubs, bridges, articulation points).
- `03_community_detection.py` – Community detection using Louvain, Label Propagation, and Spectral Clustering algorithms, plus 2D Spectral Embedding.
- `04_temporal_link_prediction.py` – Temporal evolution of the network across books and link prediction evaluation (Jaccard Coefficient, Preferential Attachment) using ROC-AUC.
- `05_network_models_comparison.py` – Comparison of the real-world Westeros network against Erdős–Rényi (ER) and Barabási–Albert (BA) random graph models.
- `06_motif_analysis.py` – 3-node network motif counting (wedges, triangles), Z-scores, Significance Profile (SP), and targeted hub-attack simulation.
- `07_weighted_link_prediction.py` – Custom Weighted Common Neighbors (WCN-E) link prediction algorithm compared against a randomized baseline.

## Installation & Usage
```bash
pip install -r requirements.txt
python 01_network_centrality.py
```