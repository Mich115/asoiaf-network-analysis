import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

base_url = "https://raw.githubusercontent.com/mathbeveridge/asoiaf/master/data/"
books = {}
trends = []

for i in range(1, 6):
    df = pd.read_csv(f"{base_url}asoiaf-book{i}-edges.csv").rename(columns=str.capitalize)
    df = df.groupby(['Source', 'Target'])['Weight'].sum().reset_index()
    books[i] = nx.from_pandas_edgelist(df, source='Source', target='Target', edge_attr='Weight')

    trends.append({
        'Tom': f"Tom {i}",
        'Postacie (Węzły)': books[i].number_of_nodes(),
        'Relacje (Krawędzie)': books[i].number_of_edges()
    })

df_trends = pd.DataFrame(trends)

G_hist_1 = nx.compose_all([books[1], books[2], books[3]])
G_test_1 = books[4]

G_hist_2 = books[3]
G_test_2 = books[4]


def ewaluacja_predykcji(G_hist, G_test):
    common_nodes = set(G_hist.nodes()).intersection(set(G_test.nodes()))

    non_edges = list(nx.non_edges(G_hist))
    non_edges = [(u, v) for u, v in non_edges if u in common_nodes and v in common_nodes]

    y_true = [1 if G_test.has_edge(u, v) else 0 for u, v in non_edges]

    preds_jaccard = list(nx.jaccard_coefficient(G_hist, non_edges))
    y_scores_jaccard = [score for u, v, score in preds_jaccard]

    preds_pref = list(nx.preferential_attachment(G_hist, non_edges))
    y_scores_pref = [score for u, v, score in preds_pref]

    auc_j = roc_auc_score(y_true, y_scores_jaccard)
    auc_p = roc_auc_score(y_true, y_scores_pref)

    trafne_krawedzie = []
    sorted_jaccard = sorted(preds_jaccard, key=lambda x: x[2], reverse=True)
    for u, v, score in sorted_jaccard:
        if G_test.has_edge(u, v):
            trafne_krawedzie.append((u, v))
        if len(trafne_krawedzie) >= 15:
            break

    return auc_j, auc_p, trafne_krawedzie


auc_j1, auc_p1, top_links_1 = ewaluacja_predykcji(G_hist_1, G_test_1)
auc_j2, auc_p2, top_links_2 = ewaluacja_predykcji(G_hist_2, G_test_2)

print("REZULTATY EVALUACJI")
print(f"Wariant 1 (Duże okno historyczne: Tomy 1-3):")
print(f"  - Jaccard Coefficient AUC: {round(auc_j1, 4)}")
print(f"  - Preferential Attachment AUC: {round(auc_p1, 4)}")
print(f"Wariant 2 (Małe okno historyczne: Tylko Tom 3):")
print(f"  - Jaccard Coefficient AUC: {round(auc_j2, 4)}")
print(f"  - Preferential Attachment AUC: {round(auc_p2, 4)}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

ax1.plot(df_trends['Tom'], df_trends['Relacje (Krawędzie)'], marker='o', color='#cc241d', linewidth=2.5,
         label='Liczba krawędzi (Relacje)')
ax1.plot(df_trends['Tom'], df_trends['Postacie (Węzły)'], marker='s', color='#458588', linewidth=2.5,
         label='Liczba węzłów (Postacie)')
ax1.set_title("Wpływ czasu na liczbę połączeń i wielkość sieci", fontsize=12, fontweight='bold')
ax1.set_ylabel("Wartość")
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.legend()
ax1.annotate('Anomalia strukturalna sagi (Tom 4):\nDrastyczny spadek aktywności sieci',
             xy=('Tom 4', 500), xytext=('Tom 1', 750),
             arrowprops=dict(facecolor='black', shrink=0.08, width=1, headwidth=6))

warianty_okien = ['Wariant 1\n(Szerokie okno: T1-T3)', 'Wariant 2\n(Wąskie okno: Tylko T3)']
x = np.arange(len(warianty_okien))
width = 0.35

ax2.bar(x - width / 2, [auc_j1, auc_j2], width, label='Jaccard Coefficient', color='#83a598', edgecolor='black')
ax2.bar(x + width / 2, [auc_p1, auc_p2], width, label='Preferential Attachment', color='#fe8019', edgecolor='black')
ax2.set_ylabel('Skuteczność predykcji (AUC-ROC)')
ax2.set_title('Wpływ wielkości okna czasowego na jakość predykcji', fontsize=12, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(warianty_okien)
ax2.set_ylim(0.5, 1.0)
ax2.grid(axis='y', linestyle='--', alpha=0.5)
ax2.legend(loc='lower left')

plt.tight_layout()

plt.figure(figsize=(12, 10))

core_nodes = [n for n, d in G_hist_1.degree() if d > 22]
sub_G = G_hist_1.subgraph(core_nodes).copy()

node_sizes = []
node_colors = []
for node in sub_G.nodes():
    deg_hist = G_hist_1.degree(node)
    deg_test = G_test_1.degree(node) if G_test_1.has_node(node) else deg_hist

    if deg_test > deg_hist * 1.2:
        node_sizes.append(650)
        node_colors.append('#b8bb26')
    else:
        node_sizes.append(250)
        node_colors.append('#fb4934')

pos = nx.spring_layout(sub_G, k=0.28, seed=42)

nx.draw_networkx_nodes(sub_G, pos, node_size=node_sizes, node_color=node_colors, edgecolors='black', linewidths=0.6)
nx.draw_networkx_labels(sub_G, pos, font_size=8, font_weight='bold')
nx.draw_networkx_edges(sub_G, pos, alpha=0.08, edge_color='gray')

widoczne_linki = [(u, v) for u, v in top_links_1 if u in sub_G.nodes() and v in sub_G.nodes()]
nx.draw_networkx_edges(sub_G, pos, edgelist=widoczne_linki, edge_color='#458588', width=3, style='dashed')

plt.title(
    "Wizualizacja zmian strukturalnych sieci (Wariant 1)\n[Niebieskie linie przerywane = Przewidziane relacje | Zielone węzły = Skok centralności]",
    fontsize=13, fontweight='bold')
plt.axis('off')

plt.show()