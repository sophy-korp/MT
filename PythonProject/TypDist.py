from urielplus import urielplus
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def compute_typological_matrix(langs, distance_type="featural", cache=True):
    """
    langs: list of language codes (glottocodes or names as strings), e.g. ["russ1263","stan1293","kore1280"]
    distance_type: one of URIEL+ supported categories ("featural","syntactic","phonological","genetic","geographic",...)
    """
    # Инициализация
    u = urielplus.URIELPlus()      # создаёт объект, загружает встроенные .npz данные
    # Опционально: включить кэш (ускоряет повторы)
    try:
        u.set_cache(cache)
    except Exception:
        # некоторые релизы/установки могут не иметь set_cache как публичный метод — безопасно игнорируем
        pass

    # Возможный вариант: интегрировать все базы (если хотите расширить покрытие)
    # u.integrate_databases()

    # Проверим, какие языки поддерживаются для этого типа (полезно при отладке)
    available = u.get_languages_with_featural_data() if distance_type == "featural" else None
    if available is not None:
        # если хотя бы одного заданного языка нет в available, предупредим
        missing = [l for l in langs if l not in available]
        if missing:
            print("Warning: these languages may lack featural data (distance might fail or be -1):", missing)

    # Если передать список, new_distance вернёт матрицу попарных расстояний
    dist_matrix = u.new_distance(distance_type, langs)
    # dist_matrix — numpy array (NxN). Соберём DataFrame для удобства.
    df = pd.DataFrame(dist_matrix, index=langs, columns=langs)
    return df, u

def plot_heatmap(df, title="Typological Distance Heatmap"):
    """
    Строит тепловую карту расстояний между языками.
    df — pandas DataFrame с матрицей расстояний
    """

    plt.figure(figsize=(6,5))

    sns.heatmap(
        df,
        annot=True,          # показывать числа
        cmap="viridis",      # цветовая схема (научно популярная)
        linewidths=0.5,
        square=True,
        cbar_kws={"label": "Typological distance"}
    )

    plt.title(title)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Глоттокоды (пример)
    RUS = "rus"
    ENG = "eng"
    KOR = "kor"

    langs = [RUS, ENG, KOR]

    print("Computing typological (featural) distances for:", langs)

    df, u = compute_typological_matrix(langs, distance_type="featural", cache=True)
    print("\nPairwise typological distance matrix (featural):")
    print(df)
    plot_heatmap(df, "Typological distances (URIEL+)")

    # Дополнительно: можно отдельно получить confidence score между двумя языками:
    try:
        conf = u.confidence_score(RUS, ENG, "featural")
        print(f"\nConfidence score (featural) between {RUS} and {ENG}: {conf}")
    except Exception:
        # не все релизы/настройки могут обеспечить confidence_score
        pass