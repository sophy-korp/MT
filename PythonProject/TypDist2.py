from urielplus import urielplus
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx

def confidence_score(lang1, lang2, distance_type):
    u = urielplus.URIELPlus()
    c = u.confidence_score(lang1, lang2, distance_type)
    print(f"\nConfidence score {distance_type} between {lang1} and {lang2}: {c}")
    #return c

def plot_heatmap(df, distance_type):
    plt.figure(figsize=(6, 5))

    sns.heatmap(
        df,
        annot=True,  # показывать числа
        fmt=".4f",
        cmap="viridis",  # цветовая схема (научно популярная)
        linewidths=0.5,
        square=True,
        cbar_kws={"label": f"{distance_type} distance"},
        vmin=0,
        vmax=1
    )
    plt.title(f"{distance_type} distance heatmap")
    plt.tight_layout()
    plt.savefig(f"figures/{distance_type} distance.png")
    plt.show()

def plot_confidence_heatmap(df, distance_type, label_suffix, title_suffix, colour):
    plt.figure(figsize=(6, 5))

    sns.heatmap(
            df,
            annot=True,
            fmt=".3f",
            cmap=f"{colour}",  # другой цвет для confidence
            linewidths=0.5,
            square=True,
            cbar_kws={"label": f"{distance_type} {label_suffix}"},
            vmin=0,
            vmax=1
        )

    plt.title(f"{distance_type} confidence heatmap: {title_suffix}")
    plt.tight_layout()
    plt.savefig(f"figures/{distance_type} {label_suffix}.png")
    plt.show()


def compute_distance_matrix(langs, distance_type, cache=True):
    u = urielplus.URIELPlus()
    u.set_cache(cache)
    dist_matrix = u.new_distance(distance_type, langs)
    # dist_matrix — numpy array (NxN). Соберём DataFrame для удобства.
    df = pd.DataFrame(dist_matrix, index=langs, columns=langs)
    return df, u

def compute_confidence_matrices(langs, distance_type):
    """
    confidence_score возвращает [completeness, consistency]:
    - completeness: насколько полно заполнены данные (нет пропусков)
    - consistency: насколько согласуются данные из разных источников (WALS, Grambank и т.д.)
    """
    u = urielplus.URIELPlus()

    n = len(langs)
    mat_completeness = np.full((n, n), np.nan)
    mat_consistency  = np.full((n, n), np.nan)

    for i, lang1 in enumerate(langs):
        for j, lang2 in enumerate(langs):
            try:
                c = list(u.confidence_score(lang1, lang2, distance_type))
                mat_completeness[i, j] = float(c[0])
                mat_consistency[i, j]  = float(c[1])
            except Exception as e:
                print(f"  Ошибка confidence_score({lang1}, {lang2}): {e}")

    df_completeness = pd.DataFrame(mat_completeness, index=langs, columns=langs)
    df_consistency  = pd.DataFrame(mat_consistency,  index=langs, columns=langs)
    return df_completeness, df_consistency

def show_distance(langs, distance_type):
    print(f"\n{'=' * 50}\n  {distance_type.upper()}\n{'=' * 50}")
    #u = urielplus.URIELPlus()
    df, u = compute_distance_matrix(langs, distance_type, cache=True)
    print(f"\nPairwise {distance_type} distance matrix (featural):")
    print(df)
    plot_heatmap(df, f"{distance_type}")

    # --- confidence ---
    df_comp, df_cons = compute_confidence_matrices(langs, distance_type)

    print(f"\nCompleteness matrix (доля непропущенных данных):")
    print(df_comp)
    plot_confidence_heatmap(
        df_comp, distance_type,
        label_suffix="completeness",
        title_suffix="data completeness",
        colour = "magma"
    )

    print(f"\nConsistency matrix (согласованность источников):")
    print(df_cons)
    plot_confidence_heatmap(
        df_cons, distance_type,
        label_suffix="consistency",
        title_suffix="data consistency",
        colour="plasma"
    )

def plot_language_network(langs, distance_type):
    """
    Строит граф языков на основе матрицы расстояний.
    df — DataFrame расстояний
    """
    df, u = compute_distance_matrix(langs, distance_type, cache=True)
    G = nx.Graph()

    # добавляем узлы
    for lang in df.index:
        G.add_node(lang)

    # добавляем рёбра с весами
    for i, lang1 in enumerate(df.index):
        for j, lang2 in enumerate(df.columns):
            if i < j:  # чтобы не дублировать
                dist = df.loc[lang1, lang2]

                if dist == -1:
                    continue  # пропускаем отсутствующие данные

                G.add_edge(lang1, lang2, weight=dist)

    # layout — ключевой момент
    pos = nx.spring_layout(G, weight="weight", seed=42)

    plt.figure(figsize=(6, 5))

    # рисуем узлы
    nx.draw_networkx_nodes(G, pos, node_size=2000)

    # рисуем рёбра
    edges = G.edges(data=True)
    weights = [d["weight"] for (_, _, d) in edges]

    nx.draw_networkx_edges(
        G,
        pos,
        #width=[w * 3 for w in weights]  # толщина = расстояние
        width=[(1 - w) * 5 for w in weights]
    )

    # подписи
    nx.draw_networkx_labels(G, pos, font_size=12)

    # подписи рёбер (расстояния)
    edge_labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in edges}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)

    plt.title(f"{distance_type} language distance network")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(f"figures/{distance_type}_network.png")
    plt.show()



if __name__ == "__main__":
    langs = ["rus", "eng", "kor"]

    #1 - максимальное различие, 0 - идентичны

    #featural distance
    #show_distance(langs, "featural")
    plot_language_network(langs, "featural")

    #syntactic
    #show_distance(langs, "syntactic")
    plot_language_network(langs, "syntactic")

    #genetic
    #show_distance(langs, "genetic")
    #plot_language_network(langs, "genetic")

    #geographic
    #show_distance(langs, "geographic")
    plot_language_network(langs, "geographic")





