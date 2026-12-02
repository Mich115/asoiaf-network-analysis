import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from networkx.algorithms import community

base_url = "https://raw.githubusercontent.com/mathbeveridge/asoiaf/master/data/"
all_dfs = []
for i in range(1, 6):
    df = pd.read_csv(f"{base_url}asoiaf-book{i}-edges.csv").rename(columns=str.capitalize)
    all_dfs.append(df)

combined_df = pd.concat(all_dfs)
final_df = combined_df.groupby(['Source', 'Target'])['Weight'].sum().reset_index()

G_real = nx.from_pandas_edgelist(final_df, source='Source', target='Target')

N = G_real.number_of_nodes()
M = G_real.number_of_edges()

print(f"Liczba węzłów (N): {N}")
print(f"Liczba krawędzi (M): {M}\n")


G_er = nx.gnm_random_graph(N, M, seed=42)

m_param = max(1, round(M / N))
G_ba = nx.barabasi_albert_graph(N, m_param, seed=42)


def oblicz_statystyki(G, nazwa):
    stats = {}
    stats['Nazwa'] = nazwa
    stats['Węzły'] = G.number_of_nodes()
    stats['Krawędzie'] = G.number_of_edges()
    stats['Gęstość'] = nx.density(G)
    stats['Liczba składowych'] = nx.number_connected_components(G)

    lcc = max(nx.connected_components(G), key=len)
    G_sub = G.subgraph(lcc)
    stats['Śr. ścieżka (LCC)'] = nx.average_shortest_path_length(G_sub)

    instancje_comm = community.louvain_communities(G, seed=42)
    stats['Liczba grup'] = len(instancje_comm)
    stats['Śr. wsp. grupowania'] = nx.average_clustering(G)
    stats['Modułowość'] = community.modularity(G, instancje_comm)

    wielkosci_grup = sorted([len(c) for c in instancje_comm], reverse=True)
    stats['Rozmiary top 3 grup'] = wielkosci_grup[:3]

    return stats, instancje_comm


stats_real, comm_real = oblicz_statystyki(G_real, "Rzeczywista (Westeros)")
stats_er, comm_er = oblicz_statystyki(G_er, "Erdős-Rényi (ER)")
stats_ba, comm_ba = oblicz_statystyki(G_ba, "Barabási-Albert (BA)")

df_stats = pd.DataFrame([stats_real, stats_er, stats_ba])
print("=== PORÓWNANIE WŁASNOŚCI SIECI ===")
print(df_stats.to_string(index=False))
print("\n")

plt.figure(figsize=(10, 5))

for G, label, color in zip([G_real, G_er, G_ba], ["Rzeczywista", "Erdős-Rényi", "Barabási-Albert"],
                           ['#d9534f', '#5cb85c', '#0275d8']):
    degrees = [d for n, d in G.degree()]
    powtorki = np.bincount(degrees)
    stopnie = np.arange(len(powtorki))
    idx = powtorki > 0
    plt.plot(stopnie[idx], powtorki[idx] / len(degrees), 'o-', label=label, color=color, alpha=0.8)

plt.title("Porównanie rozkładu stopni wierzchołków", fontsize=12, fontweight='bold')
plt.xlabel("Stopień wierzchołka (k)")
plt.ylabel("Prawdopodobieństwo P(k)")
plt.xscale('log')
plt.yscale('log')
plt.grid(True, which="both", linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.show()


def rysuj_spolecznosci(G, spolecznosci, tytul):
    plt.figure(figsize=(8, 8))

    color_map = {}
    for i, comm in enumerate(spolecznosci):
        for node in comm:
            color_map[node] = i
    kolory_wezlow = [color_map[node] for node in G.nodes()]

    rozmiary_wezlow = [G.degree(node) * 5 for node in G.nodes()]

    pos = nx.spring_layout(G, seed=42, k=0.15)

    nx.draw_networkx_nodes(G, pos, node_size=rozmiary_wezlow, node_color=kolory_wezlow, cmap=plt.cm.tab20, alpha=0.8)
    nx.draw_networkx_edges(G, pos, alpha=0.1)

    plt.title(tytul, fontsize=12, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()


rysuj_spolecznosci(G_real, comm_real, "Społeczności: Sieć Rzeczywista (Westeros)")
rysuj_spolecznosci(G_er, comm_er, "Społeczności: Model Erdős-Rényi")
rysuj_spolecznosci(G_ba, comm_ba, "Społeczności: Model Barabási-Albert")

plt.show()