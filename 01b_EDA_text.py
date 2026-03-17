"""
01b_eda_text.py — EDA completo de texto sobre los CSVs de train y test.

Lee directamente los CSV (no necesita parquet).
Guarda todo en results/EDA/text/<seccion>/

Secciones:
  1. distribucion/       — balance de clases, conteos
  2. longitud/           — nº palabras/chars por clase, boxplots, cortos vs largos
  3. top_palabras/       — unigramas y bigramas SIN stop words, por clase
  4. tfidf_discriminativo/ — TF-IDF y log-odds: qué palabras diferencian más
  5. similitud/          — near-duplicates entre clases (misma frase, distinta label)

Uso:
    python 01b_eda_text.py
    python 01b_eda_text.py --min-sim 0.7   # umbral similitud near-duplicates
"""
import argparse, re, warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

from config import TRAIN_CSV, TEST_CSV, SEED

# ── Rutas de salida ─────────────────────────────────────────────────────────
EDA_TEXT = Path("results/EDA/text")
DIR = {
    "dist":   EDA_TEXT / "distribucion",
    "long":   EDA_TEXT / "longitud",
    "top":    EDA_TEXT / "top_palabras",
    "tfidf":  EDA_TEXT / "tfidf_discriminativo",
    "sim":    EDA_TEXT / "similitud",
}
for d in DIR.values():
    d.mkdir(parents=True, exist_ok=True)

# ── Stop words español (conjunto manual amplio) ─────────────────────────────
STOP_ES = {
    "de","la","que","el","en","y","a","los","del","se","las","por","un",
    "para","con","una","su","al","lo","como","más","pero","sus","le","ya",
    "o","este","sí","porque","esta","entre","cuando","muy","sin","sobre",
    "también","me","hasta","hay","donde","quien","desde","todo","nos","durante",
    "todos","uno","les","ni","contra","otros","ese","eso","ante","ellos","e",
    "esto","mí","antes","algunos","qué","unos","yo","otro","otras","otra",
    "él","tanto","esa","estos","mucho","quienes","nada","muchos","cual","poco",
    "ella","estar","estas","algunas","algo","nosotros","mi","mis","tú","te",
    "ti","tu","tus","vosotros","vosotras","os","mío","mía","míos","mías",
    "tuyo","tuya","tuyos","tuyas","suyo","suya","suyos","suyas","nuestro",
    "nuestra","nuestros","nuestras","vuestro","vuestra","vuestros","vuestras",
    "era","es","son","fue","ser","tiene","han","ha","he","sido","está","están",
    "haber","tengo","hay","había","ser","si","no","le","les","así","bien",
    "puede","hacer","aquí","solo","donde","ver","ir","que","aunque",
}

# ── Paleta de colores ───────────────────────────────────────────────────────
COL = {"ironia": "#e74c3c", "no_ironia": "#2980b9"}

# ──────────────────────────────────────────────────────────────────────────
# UTILIDADES
# ──────────────────────────────────────────────────────────────────────────

def _savefig(path: Path, dpi: int = 150):
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"    → {path}")


def _tokenize(text: str, remove_stops: bool = True) -> list:
    """Extrae palabras ≥3 chars, opcionalmente sin stop words."""
    words = re.findall(r"[a-záéíóúñü]{3,}", str(text).lower())
    if remove_stops:
        words = [w for w in words if w not in STOP_ES]
    return words


def _bigrams(tokens: list) -> list:
    return [f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens)-1)]


def _load_train():
    merged = Path("data/train/corpus_merged.csv")
    csv = merged if merged.exists() else TRAIN_CSV
    df = pd.read_csv(csv)
    print(f"  Train: {len(df)} muestras  ({csv.name})")
    return df


# ──────────────────────────────────────────────────────────────────────────
# 1. DISTRIBUCIÓN DE CLASES
# ──────────────────────────────────────────────────────────────────────────

def sec_distribucion(df: pd.DataFrame):
    print("\n[1] Distribución de clases")

    counts = df["label"].value_counts()
    pct    = (counts / len(df) * 100).round(1)

    # Tabla resumen → CSV
    resumen = pd.DataFrame({"count": counts, "pct": pct})
    resumen.to_csv(DIR["dist"] / "clase_counts.csv")
    print(resumen.to_string())

    # Gráfico de barras con porcentajes
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(counts.index, counts.values,
                  color=[COL.get(l, "gray") for l in counts.index],
                  edgecolor="white", width=0.5)
    for bar, (lbl, cnt) in zip(bars, counts.items()):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + len(df)*0.005,
                f"{cnt}\n({pct[lbl]}%)",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title("Distribución de clases — train", fontsize=13)
    ax.set_ylabel("Nº muestras")
    ax.set_ylim(0, counts.max() * 1.15)
    _savefig(DIR["dist"] / "distribucion_clases.png")

    # Ratio de desbalance
    ratio = counts.max() / counts.min()
    print(f"  Ratio desbalance: {ratio:.2f}x  "
          f"({'desbalanceado' if ratio > 1.5 else 'equilibrado'})")


# ──────────────────────────────────────────────────────────────────────────
# 2. LONGITUD DE TEXTOS
# ──────────────────────────────────────────────────────────────────────────

def sec_longitud(df: pd.DataFrame):
    print("\n[2] Longitud de textos")

    df = df.copy()
    df["n_words"] = df["transcripcion"].str.split().str.len()
    df["n_chars"] = df["transcripcion"].str.len()

    # ── Estadísticas por clase ────────────────────────────────────────────
    stats = df.groupby("label")[["n_words","n_chars"]].describe().round(1)
    stats.to_csv(DIR["long"] / "longitud_stats.csv")
    print(stats.to_string())

    # ── Histograma de nº palabras por clase ───────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, title in zip(axes,
                               ["n_words", "n_chars"],
                               ["Nº palabras", "Nº caracteres"]):
        for lbl, grp in df.groupby("label"):
            ax.hist(grp[col], bins=40, alpha=0.6,
                    label=lbl, color=COL.get(lbl,"gray"))
        ax.set_title(title); ax.set_xlabel(col); ax.legend()
    fig.suptitle("Distribución de longitudes por clase", fontsize=13)
    _savefig(DIR["long"] / "histograma_longitud.png")

    # ── Boxplot ───────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, title in zip(axes, ["n_words","n_chars"],
                               ["Nº palabras","Nº caracteres"]):
        data  = [df.loc[df["label"]==l, col].dropna() for l in ["ironia","no_ironia"]]
        bp = ax.boxplot(data, patch_artist=True, notch=True,
                        labels=["ironia","no_ironia"])
        for patch, lbl in zip(bp["boxes"], ["ironia","no_ironia"]):
            patch.set_facecolor(COL.get(lbl,"gray"))
            patch.set_alpha(0.7)
        ax.set_title(title)
    fig.suptitle("Boxplot longitud por clase", fontsize=13)
    _savefig(DIR["long"] / "boxplot_longitud.png")

    # ── Textos cortos vs largos: ¿domina alguna clase? ────────────────────
    p25 = df["n_words"].quantile(0.25)
    p75 = df["n_words"].quantile(0.75)
    df["longitud_grupo"] = pd.cut(
        df["n_words"],
        bins=[0, p25, p75, df["n_words"].max()+1],
        labels=["corto", "medio", "largo"]
    )
    tabla = df.groupby(["longitud_grupo","label"]).size().unstack(fill_value=0)
    tabla["total"] = tabla.sum(axis=1)
    for lbl in ["ironia","no_ironia"]:
        if lbl in tabla.columns:
            tabla[f"pct_{lbl}"] = (tabla[lbl] / tabla["total"] * 100).round(1)
    tabla.to_csv(DIR["long"] / "longitud_grupo_clases.csv")
    print("\n  Longitud grupo vs clase:")
    print(tabla.to_string())

    fig, ax = plt.subplots(figsize=(7, 4))
    tabla[["ironia","no_ironia"]].plot(
        kind="bar", ax=ax,
        color=[COL["ironia"], COL["no_ironia"]],
        edgecolor="white", alpha=0.85
    )
    ax.set_title("Textos cortos / medios / largos por clase")
    ax.set_xlabel("Grupo de longitud"); ax.set_ylabel("Nº textos")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend()
    _savefig(DIR["long"] / "longitud_grupo_barras.png")

    # ── Conteo total de muestras ──────────────────────────────────────────
    total_stats = pd.DataFrame({
        "total": [len(df)],
        "ironia": [(df["label"]=="ironia").sum()],
        "no_ironia": [(df["label"]=="no_ironia").sum()],
        "mediana_palabras": [df["n_words"].median()],
        "media_palabras":   [df["n_words"].mean().round(1)],
    })
    total_stats.to_csv(DIR["long"] / "resumen_total.csv", index=False)


# ──────────────────────────────────────────────────────────────────────────
# 3. TOP PALABRAS Y N-GRAMAS (sin stop words)
# ──────────────────────────────────────────────────────────────────────────

def sec_top_palabras(df: pd.DataFrame, top_n: int = 25):
    print("\n[3] Top palabras y n-gramas")

    resultados = {}
    for lbl in ["ironia", "no_ironia"]:
        textos = df.loc[df["label"]==lbl, "transcripcion"].tolist()
        tokens_all = []
        for t in textos:
            tokens_all.extend(_tokenize(t))
        uni  = Counter(tokens_all).most_common(top_n)
        bigr = Counter(_bigrams(tokens_all)).most_common(top_n)
        resultados[lbl] = {"uni": uni, "bigr": bigr}

    # ── Figura: unigramas lado a lado ─────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f"Top-{top_n} unigramas por clase (sin stop words)", fontsize=13)
    for ax, lbl in zip(axes, ["ironia","no_ironia"]):
        ws, cs = zip(*resultados[lbl]["uni"])
        ax.barh(ws[::-1], cs[::-1], color=COL.get(lbl,"gray"), alpha=0.85)
        ax.set_title(lbl); ax.set_xlabel("Frecuencia")
        ax.tick_params(axis="y", labelsize=8)
    _savefig(DIR["top"] / "unigramas_por_clase.png")

    # ── Figura: bigramas lado a lado ──────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle(f"Top-{top_n} bigramas por clase (sin stop words)", fontsize=13)
    for ax, lbl in zip(axes, ["ironia","no_ironia"]):
        ws, cs = zip(*resultados[lbl]["bigr"])
        ax.barh(ws[::-1], cs[::-1], color=COL.get(lbl,"gray"), alpha=0.85)
        ax.set_title(lbl); ax.set_xlabel("Frecuencia")
        ax.tick_params(axis="y", labelsize=8)
    _savefig(DIR["top"] / "bigramas_por_clase.png")

    # ── Guardar CSV con frecuencias ───────────────────────────────────────
    for lbl in ["ironia","no_ironia"]:
        pd.DataFrame(resultados[lbl]["uni"],
                     columns=["palabra","freq"]).to_csv(
            DIR["top"] / f"unigramas_{lbl}.csv", index=False)
        pd.DataFrame(resultados[lbl]["bigr"],
                     columns=["bigrama","freq"]).to_csv(
            DIR["top"] / f"bigramas_{lbl}.csv", index=False)

    # ── Palabras únicas de cada clase (no aparecen en la otra) ───────────
    vocab_i  = set(w for t in df.loc[df["label"]=="ironia","transcripcion"]
                   for w in _tokenize(t))
    vocab_ni = set(w for t in df.loc[df["label"]=="no_ironia","transcripcion"]
                   for w in _tokenize(t))
    solo_i   = sorted(vocab_i - vocab_ni)
    solo_ni  = sorted(vocab_ni - vocab_i)
    pd.DataFrame({"palabra_exclusiva_ironia": solo_i}).to_csv(
        DIR["top"] / "palabras_exclusivas_ironia.csv", index=False)
    pd.DataFrame({"palabra_exclusiva_no_ironia": solo_ni}).to_csv(
        DIR["top"] / "palabras_exclusivas_no_ironia.csv", index=False)
    print(f"  Palabras exclusivas ironia   : {len(solo_i)}")
    print(f"  Palabras exclusivas no_ironia: {len(solo_ni)}")


# ──────────────────────────────────────────────────────────────────────────
# 4. TF-IDF DISCRIMINATIVO + LOG-ODDS
# ──────────────────────────────────────────────────────────────────────────

def sec_tfidf(df: pd.DataFrame, top_n: int = 30):
    print("\n[4] TF-IDF discriminativo y log-odds")

    from sklearn.feature_extraction.text import TfidfVectorizer

    # TF-IDF por clase: qué términos tienen TF-IDF alto SOLO en una clase
    vectorizer = TfidfVectorizer(
        tokenizer=_tokenize,
        token_pattern=None,
        ngram_range=(1, 2),
        max_features=10_000,
        min_df=3,
        sublinear_tf=True,
    )

    texts  = df["transcripcion"].tolist()
    labels = df["label"].tolist()
    X = vectorizer.fit_transform(texts)
    vocab = np.array(vectorizer.get_feature_names_out())

    # Media TF-IDF por clase
    idx_i  = [i for i,l in enumerate(labels) if l=="ironia"]
    idx_ni = [i for i,l in enumerate(labels) if l=="no_ironia"]
    mean_i  = np.asarray(X[idx_i].mean(axis=0)).flatten()
    mean_ni = np.asarray(X[idx_ni].mean(axis=0)).flatten()

    # Log-odds ratio: log(p_ironia / p_no_ironia)  con suavizado
    eps = 1e-9
    log_odds = np.log((mean_i + eps) / (mean_ni + eps))

    # Top términos más irónicos y más no-irónicos
    order_i  = log_odds.argsort()[::-1][:top_n]    # más irónicos
    order_ni = log_odds.argsort()[:top_n]           # más no-irónicos

    df_i  = pd.DataFrame({"termino": vocab[order_i],
                           "log_odds": log_odds[order_i].round(4),
                           "tfidf_ironia": mean_i[order_i].round(5),
                           "tfidf_no_ironia": mean_ni[order_i].round(5)})
    df_ni = pd.DataFrame({"termino": vocab[order_ni],
                           "log_odds": log_odds[order_ni].round(4),
                           "tfidf_ironia": mean_i[order_ni].round(5),
                           "tfidf_no_ironia": mean_ni[order_ni].round(5)})

    df_i.to_csv(DIR["tfidf"] / "top_terminos_ironia.csv", index=False)
    df_ni.to_csv(DIR["tfidf"] / "top_terminos_no_ironia.csv", index=False)

    # ── Figura: diverging bar chart de log-odds ───────────────────────────
    n_show = min(20, top_n)
    # Tomar los n_show más positivos y n_show más negativos
    top_idx = list(order_i[:n_show]) + list(order_ni[:n_show])
    top_terms = vocab[top_idx]
    top_lo    = log_odds[top_idx]
    colors    = [COL["ironia"] if v > 0 else COL["no_ironia"] for v in top_lo]

    # Ordenar por log-odds
    orden = np.argsort(top_lo)
    fig, ax = plt.subplots(figsize=(9, max(6, len(orden)*0.3)))
    ax.barh(range(len(orden)), top_lo[orden], color=[colors[i] for i in orden],
            alpha=0.85, edgecolor="white")
    ax.set_yticks(range(len(orden)))
    ax.set_yticklabels(top_terms[orden], fontsize=8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Log-odds  (+ → más irónico,  − → más no-irónico)")
    ax.set_title("Términos más discriminativos por clase (log-odds TF-IDF)")
    _savefig(DIR["tfidf"] / "log_odds_terminos.png", dpi=150)

    # ── Figura: heatmap TF-IDF top términos ──────────────────────────────
    heat_data = pd.DataFrame({
        "ironia":    mean_i[order_i[:15]],
        "no_ironia": mean_ni[order_i[:15]],
    }, index=vocab[order_i[:15]])
    fig, ax = plt.subplots(figsize=(6, 6))
    sns.heatmap(heat_data, annot=True, fmt=".4f", cmap="RdBu_r",
                center=0, ax=ax, linewidths=0.5)
    ax.set_title("TF-IDF medio — top términos irónicos")
    _savefig(DIR["tfidf"] / "heatmap_tfidf_top_ironicos.png")

    print(f"  Top término irónico    : {vocab[order_i[0]]}  "
          f"(log-odds={log_odds[order_i[0]]:.3f})")
    print(f"  Top término no-irónico : {vocab[order_ni[0]]}  "
          f"(log-odds={log_odds[order_ni[0]]:.3f})")


# ──────────────────────────────────────────────────────────────────────────
# 5. SIMILITUD ENTRE CLASES (near-duplicates)
# ──────────────────────────────────────────────────────────────────────────

def sec_similitud(df: pd.DataFrame, min_sim: float = 0.6, max_pairs: int = 200):
    """
    Busca pares (ironia, no_ironia) con alta similitud textual.
    Útil para ver si una misma frase cambia de clase por una sola palabra.
    Usa similitud de Jaccard sobre conjuntos de tokens sin stop words.
    """
    print("\n[5] Near-duplicates entre clases")

    df_i  = df[df["label"]=="ironia"].reset_index(drop=True)
    df_ni = df[df["label"]=="no_ironia"].reset_index(drop=True)

    # Precomputar conjuntos de tokens
    sets_i  = [set(_tokenize(t)) for t in df_i["transcripcion"]]
    sets_ni = [set(_tokenize(t)) for t in df_ni["transcripcion"]]

    pairs = []
    for i, (si, row_i) in enumerate(zip(sets_i, df_i.itertuples())):
        if not si: continue
        for j, (sni, row_ni) in enumerate(zip(sets_ni, df_ni.itertuples())):
            if not sni: continue
            inter = len(si & sni)
            union = len(si | sni)
            sim   = inter / union if union else 0
            if sim >= min_sim:
                # Diferencias: palabras que están en uno pero no en otro
                solo_en_i  = si - sni
                solo_en_ni = sni - si
                pairs.append({
                    "sim_jaccard":      round(sim, 3),
                    "id_ironia":        row_i.id,
                    "id_no_ironia":     row_ni.id,
                    "texto_ironia":     row_i.transcripcion,
                    "texto_no_ironia":  row_ni.transcripcion,
                    "palabras_solo_en_ironia":    " | ".join(sorted(solo_en_i)),
                    "palabras_solo_en_no_ironia": " | ".join(sorted(solo_en_ni)),
                    "n_palabras_dif":   len(solo_en_i) + len(solo_en_ni),
                })
        if len(pairs) >= max_pairs:
            break

    if not pairs:
        print(f"  No se encontraron pares con similitud ≥ {min_sim}")
        return

    pairs_df = pd.DataFrame(pairs).sort_values(
        ["sim_jaccard","n_palabras_dif"], ascending=[False, True])

    pairs_df.to_csv(DIR["sim"] / f"near_duplicates_sim{min_sim}.csv", index=False)
    print(f"  Pares encontrados: {len(pairs_df)}")
    print(f"  Similitud media  : {pairs_df['sim_jaccard'].mean():.3f}")
    print(f"  Pares con ≤2 palabras de diferencia: "
          f"{(pairs_df['n_palabras_dif'] <= 2).sum()}")

    # ── Mostrar los 5 más similares ───────────────────────────────────────
    print("\n  Top-5 pares más similares:")
    for _, row in pairs_df.head(5).iterrows():
        print(f"\n  sim={row['sim_jaccard']:.3f}  Δpalabras={row['n_palabras_dif']}")
        print(f"    IRONIA   : {row['texto_ironia'][:100]}")
        print(f"    NO_IRONIA: {row['texto_no_ironia'][:100]}")
        print(f"    Solo en ironia   : {row['palabras_solo_en_ironia']}")
        print(f"    Solo en no_ironia: {row['palabras_solo_en_no_ironia']}")

    # ── Distribución de similitud ─────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(pairs_df["sim_jaccard"], bins=20,
                 color=COL["ironia"], alpha=0.8, edgecolor="white")
    axes[0].set_title("Distribución similitud Jaccard\n(pares ironia↔no_ironia)")
    axes[0].set_xlabel("Similitud Jaccard")

    axes[1].hist(pairs_df["n_palabras_dif"].clip(0, 20), bins=20,
                 color=COL["no_ironia"], alpha=0.8, edgecolor="white")
    axes[1].set_title("Nº de palabras que diferencian el par")
    axes[1].set_xlabel("Palabras distintas")

    fig.suptitle("Near-duplicates entre clases", fontsize=13)
    _savefig(DIR["sim"] / "near_duplicates_distribucion.png")

    # ── Heatmap: palabras más frecuentes como "diferenciadores" ──────────
    all_diff_i  = Counter()
    all_diff_ni = Counter()
    for _, row in pairs_df.iterrows():
        for w in row["palabras_solo_en_ironia"].split(" | "):
            if w: all_diff_i[w] += 1
        for w in row["palabras_solo_en_no_ironia"].split(" | "):
            if w: all_diff_ni[w] += 1

    top_diff = 15
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Palabras que más diferencian pares similares", fontsize=13)
    for ax, counter, lbl in zip(axes,
                                  [all_diff_i, all_diff_ni],
                                  ["ironia","no_ironia"]):
        if not counter:
            ax.axis("off"); continue
        ws, cs = zip(*counter.most_common(top_diff))
        ax.barh(ws[::-1], cs[::-1], color=COL.get(lbl,"gray"), alpha=0.85)
        ax.set_title(f"Palabras únicas del lado {lbl}")
        ax.set_xlabel("Frecuencia como diferenciador")
        ax.tick_params(axis="y", labelsize=9)
    _savefig(DIR["sim"] / "palabras_diferenciadoras.png")


# ──────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EDA Texto — IberLEF 2026")
    parser.add_argument("--min-sim", type=float, default=0.6,
                        help="Umbral mínimo similitud Jaccard para near-duplicates")
    parser.add_argument("--top-n", type=int, default=25,
                        help="Top N términos para gráficos")
    args = parser.parse_args()

    # Cargar train
    merged = Path("data/train/corpus_merged.csv")
    train_df = pd.read_csv(merged if merged.exists() else TRAIN_CSV)
    test_df  = pd.read_csv(TEST_CSV)
    print(f"\nTrain: {len(train_df)} muestras")
    print(f"Test : {len(test_df)} muestras")
    print(f"Clases train: {train_df['label'].value_counts().to_dict()}")

    # ── Secciones ─────────────────────────────────────────────────────────
    sec_distribucion(train_df)
    sec_longitud(train_df)
    sec_top_palabras(train_df, top_n=args.top_n)
    sec_tfidf(train_df, top_n=args.top_n)
    sec_similitud(train_df, min_sim=args.min_sim)

    print(f"\n✓ EDA texto completado. Resultados en: {EDA_TEXT}")
    print("  Estructura:")
    for d in sorted(EDA_TEXT.rglob("*")):
        if d.is_file():
            print(f"    {d.relative_to(EDA_TEXT)}")
