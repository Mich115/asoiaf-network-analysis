import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

base_url = "https://raw.githubusercontent.com/mathbeveridge/asoiaf/master/data/"
books = []
for i in range(1, 6):
    books.append("asoiaf-book" + str(i) + "-edges.csv")

all_dfs = []
for book in books:
    df = pd.read_csv(base_url + book)

    new_cols = []
    for c in df.columns:
        new_cols.append(c.capitalize())
    df.columns = new_cols

    all_dfs.append(df)

combined_df = pd.concat(all_dfs)
final_df = combined_df.groupby(['Source', 'Target'])['Weight'].sum().reset_index()
G = nx.from_pandas_edgelist(final_df, source='Source', target='Target', edge_attr='Weight')

print("Charakterystyka grafu ") #nieskierowany, ważony, niepełny, spójny
if G.is_directed():
    print("Rodzaj grafu: Skierowany")
else:
    print("Rodzaj grafu: Nieskierowany (ważony)")

print("Rząd (liczba wierzchołków V): " + str(G.number_of_nodes()))
print("Rozmiar (liczba krawędzi E): " + str(G.number_of_edges()))

# Miary centralności
deg_cent = nx.degree_centrality(G)  # Stopień
clos_cent = nx.closeness_centrality(G)  # Bliskość
bet_cent = nx.betweenness_centrality(G)  # Pośrednictwo wierzchołków
edge_bet = nx.edge_betweenness_centrality(G)  # Pośrednictwo krawędzi

def pokaz_top(slownik, nazwa, ile=5):
    elementy = list(slownik.items())
    elementy.sort(key=lambda x: x[1], reverse=True)
    print("\nNajważniejsze " + nazwa + ":")
    for i in range(min(ile, len(elementy))):
        print(str(i + 1) + ". " + str(elementy[i][0]) + " -> Wynik: " + str(round(elementy[i][1], 4)))

pokaz_top(deg_cent, "Wierzchołki (Stopień)") #Liczba sąsiadów
pokaz_top(clos_cent, "Wierzchołki (Bliskość)") #Jak szybko dociera do innych
pokaz_top(bet_cent, "Wierzchołki (Pośrednictwo)") #Postać łącząca róźne rody
pokaz_top(edge_bet, "Krawędzie (Pośrednictwo)") #jak ważna jest konkretna relacja

# Macierze dla podgrafu
print("\n Macierze dla podgrafu - 10 wierzchołków")
wezly = list(G.nodes())
podgraf_wezly = wezly[:10]

sub = G.subgraph(podgraf_wezly)

print("\nMacierz sąsiedztwa:")
print(nx.to_pandas_adjacency(sub))

print("\nMacierz incydencji:")
inc_mat = nx.incidence_matrix(sub).todense()
print(pd.DataFrame(inc_mat, index=podgraf_wezly))

plt.figure(figsize=(22, 14))

pos = nx.spring_layout(G, k=15, iterations=100, seed=42)

rozmiary_kropek = []
for n in G.nodes():
    wartosc = bet_cent[n]
    rozmiar = (wartosc * 15000) + 20
    rozmiary_kropek.append(rozmiar)

nx.draw_networkx_edges(G, pos, alpha=0.03, edge_color='gray', width=0.5)

nx.draw_networkx_nodes(G, pos,
                       node_size=rozmiary_kropek,
                       node_color='skyblue',
                       edgecolors='white',
                       linewidths=0.5,
                       alpha=0.9)

for n in G.nodes():
    if bet_cent[n] > 0.03:
        x_coord, y_coord = pos[n]
        plt.text(x_coord, y_coord + 0.03, s=n,
                 fontsize=10,
                 fontweight='bold',
                 ha='center',
                 bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', boxstyle='round,pad=0.2'))

plt.title("Gra o Tron bohaterowie", fontsize=20)
plt.axis('off')
plt.tight_layout()
plt.show()