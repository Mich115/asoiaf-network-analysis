import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

base_url = "https://raw.githubusercontent.com/mathbeveridge/asoiaf/master/data/"
books = ["asoiaf-book" + str(i) + "-edges.csv" for i in range(1, 6)]

all_dfs = []
for book in books:
    df = pd.read_csv(base_url + book)
    df.columns = [c.capitalize() for c in df.columns]
    all_dfs.append(df)

combined_df = pd.concat(all_dfs)
final_df = combined_df.groupby(['Source', 'Target'])['Weight'].sum().reset_index()
G = nx.from_pandas_edgelist(final_df, source='Source', target='Target', edge_attr='Weight')

print(f"Graf załadowany: {G.number_of_nodes()} wierzchołków, {G.number_of_edges()} krawędzi.\n")

density = nx.density(G)
print(f"# Gęstość sieci: {density:.4f}")

LCC = G.subgraph(max(nx.connected_components(G), key=len))
diameter = nx.diameter(LCC)
avg_path = nx.average_shortest_path_length(LCC)

print(f"# Średnica sieci (LCC): {diameter}")
print(f"# Średnia długość ścieżki (LCC): {avg_path:.2f}")

def znajdz_sciezke(start, stop):
    print(f"\n# Najkrótsza ścieżka między {start} a {stop}:")
    try:
        path = nx.shortest_path(G, source=start, target=stop, weight='Weight')
        print(" -> ".join(path))
    except nx.NetworkXNoPath:
        print("Brak połączenia między postaciami.")
    except KeyError:
        print("Nie znaleziono takiej postaci w grafie.")

znajdz_sciezke("Jon-Snow", "Daenerys-Targaryen")

deg_cent = nx.degree_centrality(G)
bet_cent = nx.betweenness_centrality(G)
edge_bet = nx.edge_betweenness_centrality(G)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Rozkłady statystyczne sieci', fontsize=16)

# Rozkład ścieżek
path_lengths = [l for target_dist in nx.all_pairs_shortest_path_length(G) for l in target_dist[1].values() if l > 0]
axes[0, 0].hist(path_lengths, bins=range(max(path_lengths)+2), color='skyblue', edgecolor='black')
axes[0, 0].set_title("5. Rozkład długości ścieżek")

# Rozkład centralności stopnia
axes[0, 1].hist(list(deg_cent.values()), bins=20, color='lightgreen', edgecolor='black')
axes[0, 1].set_title("6a. Rozkład centralności stopnia")

# Rozkład centralności pośrednictwa (wierzchołki)
axes[1, 0].hist(list(bet_cent.values()), bins=20, color='salmon', edgecolor='black')
axes[1, 0].set_title("6b. Rozkład centralności pośrednictwa (V)")

# Rozkład centralności pośrednictwa (krawędzie)
axes[1, 1].hist(list(edge_bet.values()), bins=20, color='gold', edgecolor='black')
axes[1, 1].set_title("6c. Rozkład centralności pośrednictwa (E)")

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

pagerank = nx.pagerank(G, weight='Weight')
elementy_pr = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)
print("\n# Top 5 PageRank:")
for i in range(5):
    print(f"{i+1}. {elementy_pr[i][0]}: {elementy_pr[i][1]:.4f}")

components = list(nx.connected_components(G))
print(f"\n# Składowe spójne: {len(components)}")
print(f"Wielkość największej składowej: {len(max(components, key=len))} węzłów")

node_conn = nx.node_connectivity(G)
print(f"\n# k-spójność węzłowa grafu: {node_conn}")

hubs = [n for n, v in deg_cent.items() if v > np.percentile(list(deg_cent.values()), 95)]
bridges = list(nx.bridges(G))
articulation_points = list(nx.articulation_points(G))

print(f"\n# Kategorie:")
print(f"- Huby (Top 5%): {', '.join(hubs[:5])}...")
print(f"- Mosty (Krawędzie krytyczne): {len(bridges)}")
print(f"- Przeguby (Węzły krytyczne): {len(articulation_points)}")

all_cliques = list(nx.find_cliques(G))
max_clique = max(all_cliques, key=len)
k_core = nx.k_core(G, k=10)

print(f"\n# Kliki:")
print(f"- Rozmiar największej kliki: {len(max_clique)} ({', '.join(max_clique)})")
print(f"- Liczba węzłów w 10-podklice (10-core): {len(k_core)}")

plt.figure(figsize=(12, 8))
pos = nx.spring_layout(G, k=0.15, seed=42)
node_sizes = [v * 5000 for v in deg_cent.values()]

nx.draw_networkx_edges(G, pos, alpha=0.1, edge_color='gray')
nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color='skyblue', alpha=0.8)

top_nodes = sorted(deg_cent, key=deg_cent.get, reverse=True)[:15]
labels = {n: n for n in top_nodes}
nx.draw_networkx_labels(G, pos, labels, font_size=8, font_weight='bold')

plt.title("Bliskość")
plt.axis('off')
plt.show()
clos_cent = nx.closeness_centrality(G)

plt.figure(figsize=(10, 6))

plt.hist(list(clos_cent.values()), bins=25, color='orchid', edgecolor='black', alpha=0.8)

plt.title("Rozkład centralności bliskości", fontsize=14)
plt.xlabel("Wartość centralności bliskości", fontsize=12)
plt.ylabel("Liczba wierzchołków", fontsize=12)

plt.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()