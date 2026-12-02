import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

base_url = "https://raw.githubusercontent.com/mathbeveridge/asoiaf/master/data/"
all_dfs = []
for i in range(1, 6):
    df = pd.read_csv(f"{base_url}asoiaf-book{i}-edges.csv").rename(columns=str.capitalize)
    all_dfs.append(df)

combined_df = pd.concat(all_dfs)
final_df = combined_df.groupby(['Source', 'Target'])['Weight'].sum().reset_index()

G_real = nx.from_pandas_edgelist(final_df, source='Source', target='Target', edge_attr='Weight')

N_nodes = G_real.number_of_nodes()
M_edges = G_real.number_of_edges()

G_rand = nx.gnm_random_graph(N_nodes, M_edges)

for u, v in G_rand.edges():
    G_rand[u][v]['Weight'] = np.random.randint(1, 50)

def custom_link_prediction_wcne(G):

    scores = {}
    nodes = list(G.nodes())

    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            u = nodes[i]
            v = nodes[j]

            if not G.has_edge(u, v):
                common_neighbors = list(nx.common_neighbors(G, u, v))
                score = 0.0

                for w in common_neighbors:
                    w_u_w = G[u][w].get('Weight', 1)
                    w_v_w = G[v][w].get('Weight', 1)

                    deg_w = G.degree(w)

                    score += (w_u_w + w_v_w) / np.log(1 + deg_w)

                if score > 0:
                    scores[(u, v)] = score

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)

results_real = custom_link_prediction_wcne(G_real)

results_rand = custom_link_prediction_wcne(G_rand)

print("             Wynik testów            ")
print(f"Parametry bazowe sieci: Węzły (N) = {N_nodes}, Krawędzie (M) = {M_edges}")
print(f"Liczba par z szansą na połączenie (Score > 0):")
print(f"  - W sieci rzeczywistej (ASoIaF): {len(results_real)}")
print(f"  - W sieci losowej (Erdos-Renyi): {len(results_rand)}")

print("Top 5 najbardziej prawdopodobnych nowych połączeń w Westeros:")
for pair, score in results_real[:5]:
    print(f"   {pair[0]} <---> {pair[1]}  (Score: {score:.2f})")

scores_real_vals = [score for _, score in results_real]
scores_rand_vals = [score for _, score in results_rand]

plt.figure(figsize=(10, 5))
plt.hist(scores_real_vals, bins=30, alpha=0.6, label='Sieć Rzeczywista (ASoIaF)', color='#d9534f', log=True)
plt.hist(scores_rand_vals, bins=30, alpha=0.6, label='Sieć Losowa (Gnm)', color='#5cb85c', log=True)

plt.title("Zadanie 7: Porównanie rozkładu wartości wskaźnika WCN-E (Skala logarytmiczna)", fontweight='bold',
          fontsize=12)
plt.xlabel("Wartość wskaźnika Score (Prawdopodobieństwo połączenia)")
plt.ylabel("Liczba par węzłów (Log)")
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()

plt.show()