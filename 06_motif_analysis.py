import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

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


def count_3_motifs(G):
    triangles = sum(nx.triangles(G).values()) // 3

    total_wedges = sum(d * (d - 1) // 2 for n, d in G.degree())

    open_triads = total_wedges - (3 * triangles)

    return {"Otwarty Triad (Wedge)": open_triads, "Trójkąt (Triangle)": triangles}


real_motifs = count_3_motifs(G_real)

NUM_SIMULATIONS = 100
rand_counts = {"Otwarty Triad (Wedge)": [], "Trójkąt (Triangle)": []}

for _ in range(NUM_SIMULATIONS):
    G_rand = nx.gnm_random_graph(N, M)
    counts = count_3_motifs(G_rand)
    rand_counts["Otwarty Triad (Wedge)"].append(counts["Otwarty Triad (Wedge)"])
    rand_counts["Trójkąt (Triangle)"].append(counts["Trójkąt (Triangle)"])

motifs_keys = list(real_motifs.keys())
z_scores = {}
p_values = {}
mean_rand = {}

for key in motifs_keys:
    arr = np.array(rand_counts[key])
    mean_rand[key] = np.mean(arr)
    std_rand = np.std(arr) if np.std(arr) > 0 else 1

    z_scores[key] = (real_motifs[key] - mean_rand[key]) / std_rand

    p_values[key] = np.sum(arr >= real_motifs[key]) / NUM_SIMULATIONS
    if p_values[key] == 0:
        p_values[key] = 1 / NUM_SIMULATIONS

z_vector = np.array([z_scores[k] for k in motifs_keys])
sp_vector = z_vector / np.sqrt(np.sum(z_vector ** 2))
sp_scores = dict(zip(motifs_keys, sp_vector))

print("Wyniki analizy motywów (REAL VS RANDOM)")
for key in motifs_keys:
    print(f"Motyw: {key}")
    print(f"  - Liczba w sieci rzeczywistej: {real_motifs[key]}")
    print(f"  - Średnia w sieci losowej:    {mean_rand[key]:.2f}")
    print(f"  - Z-score:                     {z_scores[key]:.2f}")
    print(f"  - P-value:                     {p_values[key]}")
    print(f"  - Significance Profile (SP):   {sp_scores[key]:.4f}\n")

G_attack = G_real.copy()
steps = list(range(0, 51, 5))  # -5 węzłów
attack_results = {"Otwarty Triad (Wedge)": [], "Trójkąt (Triangle)": []}

init_m = count_3_motifs(G_attack)
attack_results["Otwarty Triad (Wedge)"].append(init_m["Otwarty Triad (Wedge)"])
attack_results["Trójkąt (Triangle)"].append(init_m["Trójkąt (Triangle)"])

for i in range(5, 51, 5):
    deg_dict = dict(G_attack.degree())
    sorted_nodes = sorted(deg_dict, key=deg_dict.get, reverse=True)
    nodes_to_remove = sorted_nodes[:5]

    G_attack.remove_nodes_from(nodes_to_remove)

    current_m = count_3_motifs(G_attack)
    attack_results["Otwarty Triad (Wedge)"].append(current_m["Otwarty Triad (Wedge)"])
    attack_results["Trójkąt (Triangle)"].append(current_m["Trójkąt (Triangle)"])

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

x = np.arange(len(motifs_keys))
width = 0.35
axes[0].bar(x - width / 2, [real_motifs[k] for k in motifs_keys], width, label='Sieć Rzeczywista', color='#d9534f')
axes[0].bar(x + width / 2, [mean_rand[k] for k in motifs_keys], width, label='Sieć Losowa (Średnia)', color='#5cb85c')
axes[0].set_title("Częstość występowania motywów", fontweight='bold')
axes[0].set_xticks(x)
axes[0].set_xticklabels(motifs_keys)
axes[0].set_ylabel("Liczba motywów")
axes[0].grid(True, linestyle='--', alpha=0.5)
axes[0].legend()

axes[1].plot(motifs_keys, [sp_scores[k] for k in motifs_keys], 'o--', color='#0275d8', linewidth=2, markersize=8)
axes[1].axhline(0, color='gray', linestyle=':')
axes[1].set_title("Significance Profile (Profil Istotności SP)", fontweight='bold')
axes[1].set_ylabel("Wartość SP")
axes[1].grid(True, linestyle='--', alpha=0.5)

axes[2].plot(steps, attack_results["Otwarty Triad (Wedge)"], 'o-', label='Otwarty Triad (Wedge)', color='#f0ad4e')
axes[2].plot(steps, attack_results["Trójkąt (Triangle)"], 's-', label='Trójkąt (Triangle)', color='#5bc0de')
axes[2].set_title("Spadek liczby motywów podczas ataku", fontweight='bold')
axes[2].set_xlabel("Liczba usuniętych kluczowych postaci (hubów)")
axes[2].set_ylabel("Aktualna liczba motywów w sieci")
axes[2].grid(True, linestyle='--', alpha=0.5)
axes[2].legend()

plt.tight_layout()
plt.show()