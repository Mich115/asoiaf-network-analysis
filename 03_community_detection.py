import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import community.community_louvain as louvain
from sklearn.cluster import SpectralClustering
from sklearn.manifold import SpectralEmbedding

base_url = "https://raw.githubusercontent.com/mathbeveridge/asoiaf/master/data/"
all_dfs = [pd.read_csv(f"{base_url}asoiaf-book{i}-edges.csv").rename(columns=str.capitalize) for i in range(1, 6)]
G = nx.from_pandas_edgelist(pd.concat(all_dfs).groupby(['Source', 'Target'])['Weight'].sum().reset_index(),
                            source='Source', target='Target', edge_attr='Weight')

# Louvain
part_louvain = louvain.best_partition(G, weight='Weight')

# Label Propagation
comm_lp = list(nx.community.label_propagation_communities(G))
part_lp = {node: i for i, c in enumerate(comm_lp) for node in c}

# Spectral Clustering
adj_matrix = nx.to_numpy_array(G)
sc = SpectralClustering(n_clusters=6, affinity='precomputed', random_state=42)
part_spectral = {node: label for node, label in zip(G.nodes(), sc.fit_predict(adj_matrix))}


def print_stats(partition, name):
    groups = {}
    for n, c in partition.items(): groups.setdefault(c, []).append(n)
    list_groups = [set(g) for g in groups.values()]

    print(f"{name}")
    print(f"Liczba grup: {len(list_groups)}")
    print(f"Modułowość: {round(nx.community.modularity(G, list_groups), 4)}")
    print(f"Średni wsp. grupowania: {round(nx.average_clustering(G), 4)}")
    print(f"Rozkład wielkości grup: {sorted([len(g) for g in list_groups], reverse=True)[:5]} ... (top 5)")
    return sorted([len(g) for g in list_groups], reverse=True)


sizes_louvain = print_stats(part_louvain, "LOUVAIN")
sizes_lp = print_stats(part_lp, "LABEL PROPAGATION")
sizes_spectral = print_stats(part_spectral, "SPECTRAL CLUSTERING")

plt.figure(figsize=(18, 5))
plt.subplot(131)
plt.hist(sizes_louvain, bins=15, color='skyblue', edgecolor='black')
plt.title("Histogram: Louvain")
plt.xlabel("Wielkość grupy")

plt.subplot(132)
plt.hist(sizes_lp, bins=15, color='lightgreen', edgecolor='black')
plt.title("Histogram: Label Propagation")
plt.xlabel("Wielkość grupy")

plt.subplot(133)
plt.hist(sizes_spectral, bins=10, color='salmon', edgecolor='black')
plt.title("Histogram: Spectral Clustering")
plt.xlabel("Wielkość grupy")
plt.tight_layout()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 9))

# Spring Layout
pos = nx.spring_layout(G, k=0.15, seed=42)
nx.draw_networkx_nodes(G, pos, node_size=40, node_color=list(part_louvain.values()), cmap=plt.cm.tab20, ax=ax1)
nx.draw_networkx_edges(G, pos, alpha=0.05, ax=ax1)
ax1.set_title("Wizualizacja Relacji (Spring Layout)")
ax1.axis('off')

emb = SpectralEmbedding(n_components=2, affinity='precomputed', random_state=42).fit_transform(adj_matrix)
ax2.scatter(emb[:, 0], emb[:, 1], c=list(part_louvain.values()), cmap=plt.cm.tab20, s=50, alpha=0.8)
ax2.set_title("Graph Embedding (Spectral Embedding 2D)")

plt.show()