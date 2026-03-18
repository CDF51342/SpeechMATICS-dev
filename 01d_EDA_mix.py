"""
01d_EDA_mix.py — Análisis acústico de pares texto-idéntico
con distinta etiqueta (ironia vs no_ironia).

Si el texto es idéntico y la etiqueta cambia, la diferencia SOLO puede
estar en el audio. Este script aísla esos pares y mide qué features
acústicos los separan mejor.

Requiere:
    data/cache/EDA/audio_features_train.parquet  (de 01a)
    data/train/corpus_*.csv  (o corpus_merged.csv)

Guarda en: results/EDA/audio/duplicates/

Secciones:
  A. Identificación de pares duplicados
  B. Violin plots de features prosódicas sobre duplicados
  C. Radar chart — firma acústica ironia vs no_ironia
  D. Scatter matrix de features clave
  E. Análisis de diferencias por par (irónico − no-irónico)
  F. Ranking de features más discriminativas en duplicados (Mann-Whitney)

Uso:
    python 01d_EDA_mix.py
    python 01d_EDA_mix.py --min-jaccard 0.95  # más estricto
"""
import argparse, warnings, re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# ── Rutas ───────────────────────────────────────────────────────────────────
CACHE_EDA  = Path("data/cache/EDA")
PARQUET_TR = CACHE_EDA / "audio_features_train.parquet"
OUT_DIR    = Path("results/EDA/audio/duplicates")
OUT_DIR.mkdir(parents=True, exist_ok=True)

COL    = {"ironia": "#e74c3c", "no_ironia": "#2980b9"}
ALPHA  = 0.75

# ── Features a analizar (agrupadas por categoría) ───────────────────────────
FEAT_GRUPOS = {
    "Prosodia (pitch)": [
        "pitch_std", "pitch_range", "pitch_slope_end",
        "pitch_mean", "pitch_median", "voiced_ratio",
    ],
    "Energía / dinámica": [
        "rms", "mfcc_1", "mfcc_1_std",
        "silence_ratio", "onset_strength_mean", "onset_strength_std",
    ],
    "Espectral": [
        "spectral_centroid", "spectral_rolloff",
        "spectral_bandwidth", "spectral_flatness",
    ],
    "Articulación (MFCCs 2-6)": [
        "mfcc_2", "mfcc_3", "mfcc_4", "mfcc_5", "mfcc_6",
        "delta_mfcc_2", "delta_mfcc_3",
    ],
    "Ritmo": ["tempo_bpm", "duracion_s", "zcr"],
}

# Features candidatas a ser "firma de ironía" (basado en teoría prosódica)
FEAT_FIRMA = [
    "pitch_std",          # variación de tono — ironía exagera la entonación
    "pitch_range",        # rango tonal
    "pitch_slope_end",    # caída/subida final del tono
    "rms",                # energía media
    "mfcc_1_std",         # variación de energía frame a frame
    "spectral_centroid",  # brillo — voz tensa/enfatizada
    "spectral_flatness",  # "frialdad" espectral
    "silence_ratio",      # pausas dramáticas
    "voiced_ratio",       # ratio de voz sonora vs sorda
    "onset_strength_mean",# fuerza de los ataques de voz
    "tempo_bpm",          # velocidad de habla
    "zcr",               # cruces por cero
]


# ──────────────────────────────────────────────────────────────────────────
# UTILIDADES
# ──────────────────────────────────────────────────────────────────────────

def _savefig(path: Path, dpi: int = 150):
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"  → {path.relative_to(OUT_DIR.parent.parent.parent)}")


def _normalizar_texto(t: str) -> str:
    """Normalización mínima para comparar textos: lower + strip espacios."""
    return re.sub(r"\s+", " ", str(t).lower().strip())


def _mannwhitney(a, b):
    """Mann-Whitney U con effect size rank-biserial. Devuelve (p, effect)."""
    a, b = a.dropna(), b.dropna()
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan
    U, p  = stats.mannwhitneyu(a, b, alternative="two-sided")
    r     = abs(U / (len(a) * len(b)) - 0.5) * 2   # rank-biserial ∈ [0,1]
    return round(p, 5), round(r, 4)


# ──────────────────────────────────────────────────────────────────────────
# A. IDENTIFICACIÓN DE PARES DUPLICADOS
# ──────────────────────────────────────────────────────────────────────────

def identificar_duplicados(feat_df: pd.DataFrame) -> pd.DataFrame:
    """
    Encuentra textos idénticos (tras normalización) con etiquetas distintas.
    Devuelve un DataFrame con los features acústicos de esos textos,
    marcados con su grupo de duplicado.
    """
    print("\n[A] Identificando textos duplicados con etiqueta distinta")

    feat_df = feat_df.copy()
    feat_df["texto_norm"] = feat_df["transcripcion"].apply(_normalizar_texto)

    # Agrupar por texto normalizado
    grupos = feat_df.groupby("texto_norm")["label"].nunique()
    textos_ambig = grupos[grupos > 1].index   # textos con ambas etiquetas

    dup_df = feat_df[feat_df["texto_norm"].isin(textos_ambig)].copy()

    # Asignar ID de grupo (mismo texto = mismo grupo)
    texto_to_gid = {t: i for i, t in enumerate(textos_ambig)}
    dup_df["grupo_id"] = dup_df["texto_norm"].map(texto_to_gid)

    n_textos_unicos = len(textos_ambig)
    n_total_filas   = len(dup_df)
    n_ironia        = (dup_df["label"] == "ironia").sum()
    n_no_ironia     = (dup_df["label"] == "no_ironia").sum()

    print(f"  Textos únicos ambiguos    : {n_textos_unicos}")
    print(f"  Total audios en duplicados: {n_total_filas}")
    print(f"    → ironia   : {n_ironia}")
    print(f"    → no_ironia: {n_no_ironia}")

    # Guardar lista de textos duplicados con sus audios
    resumen = dup_df[["grupo_id","id","label","transcripcion"]].sort_values(
        ["grupo_id","label"])
    resumen.to_csv(OUT_DIR / "textos_duplicados_ambiguos.csv", index=False)
    print(f"  CSV guardado: textos_duplicados_ambiguos.csv")

    # Distribución de cuántas veces aparece cada texto
    conteos = dup_df.groupby("texto_norm")["id"].count()
    print(f"\n  Apariciones por texto duplicado:")
    print(conteos.value_counts().to_string())

    return dup_df


# ──────────────────────────────────────────────────────────────────────────
# B. VIOLIN PLOTS — features prosódicas sobre duplicados
# ──────────────────────────────────────────────────────────────────────────

def violin_plots(dup_df: pd.DataFrame):
    """
    Violin + jitter plot de cada feature sobre los duplicados.
    El violin muestra la distribución completa; los puntos muestran
    cada audio individual — con tan pocos datos es más honesto que
    solo el violin.
    """
    print("\n[B] Violin plots sobre duplicados")

    for grupo_nombre, feats in FEAT_GRUPOS.items():
        feats_ok = [f for f in feats if f in dup_df.columns]
        if not feats_ok:
            continue

        n = len(feats_ok)
        ncols = min(3, n)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols,
                                  figsize=(5*ncols, 4*nrows), squeeze=False)
        fig.suptitle(f"Distribución — {grupo_nombre}\n"
                     f"(solo textos idénticos con etiqueta distinta, n={len(dup_df)})",
                     fontsize=12)

        for idx, feat in enumerate(feats_ok):
            ax   = axes[idx // ncols][idx % ncols]
            data = [dup_df.loc[dup_df["label"]==l, feat].dropna()
                    for l in ["ironia", "no_ironia"]]

            # Violin
            parts = ax.violinplot(data, positions=[0, 1],
                                   showmedians=True, showextrema=True)
            for pc, lbl in zip(parts["bodies"], ["ironia","no_ironia"]):
                pc.set_facecolor(COL[lbl]); pc.set_alpha(0.5)
            parts["cmedians"].set_color("black")
            parts["cmedians"].set_linewidth(2)

            # Jitter (puntos individuales)
            for pos, lbl in zip([0, 1], ["ironia","no_ironia"]):
                vals = dup_df.loc[dup_df["label"]==lbl, feat].dropna()
                jitter = np.random.default_rng(42).uniform(
                    -0.08, 0.08, len(vals))
                ax.scatter(pos + jitter, vals, s=18, alpha=0.5,
                           color=COL[lbl], zorder=3)

            ax.set_xticks([0, 1])
            ax.set_xticklabels(["ironia", "no_ironia"], fontsize=9)
            ax.set_title(feat, fontsize=9)

            # Anotar p-value Mann-Whitney
            p, eff = _mannwhitney(
                dup_df.loc[dup_df["label"]=="ironia",    feat],
                dup_df.loc[dup_df["label"]=="no_ironia", feat],
            )
            sig = "***" if p < 0.001 else ("**" if p < 0.01
                  else ("*" if p < 0.05 else "ns"))
            ax.set_xlabel(f"p={p:.4f} {sig}  |  eff={eff:.3f}",
                          fontsize=8, color="gray")

        # Ocultar ejes vacíos
        for idx in range(len(feats_ok), nrows*ncols):
            axes[idx // ncols][idx % ncols].axis("off")

        safe = grupo_nombre.replace(" ","_").replace("/","_").replace("(","").replace(")","")
        _savefig(OUT_DIR / f"violin_{safe}.png")


# ──────────────────────────────────────────────────────────────────────────
# C. RADAR CHART — firma acústica de ironía vs no-ironía
# ──────────────────────────────────────────────────────────────────────────

def radar_chart(dup_df: pd.DataFrame):
    """
    Spider/radar chart con los features de FEAT_FIRMA normalizados a [0,1].
    Un polígono por clase. Muestra la "firma acústica" de la ironía.
    """
    print("\n[C] Radar chart — firma acústica")

    feats = [f for f in FEAT_FIRMA if f in dup_df.columns]
    if len(feats) < 4:
        print("  ⚠  Menos de 4 features disponibles, omitiendo radar")
        return

    # Normalizar a [0,1] globalmente para que el radar sea comparable
    medias = {}
    for lbl in ["ironia", "no_ironia"]:
        sub = dup_df[dup_df["label"] == lbl][feats].dropna()
        medias[lbl] = sub.median()

    all_vals = pd.concat([medias["ironia"], medias["no_ironia"]])
    vmin = all_vals.groupby(level=0).min() if False else all_vals
    # Normalización min-max sobre medianas de ambas clases
    combined = pd.DataFrame(medias)
    norm = (combined - combined.min(axis=1).values.reshape(-1,1)) / \
           (combined.max(axis=1) - combined.min(axis=1) + 1e-9).values.reshape(-1,1)

    N      = len(feats)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]   # cerrar el polígono

    fig, ax = plt.subplots(figsize=(9, 9),
                            subplot_kw=dict(projection="polar"))

    for lbl, color in COL.items():
        vals = norm[lbl].tolist() + norm[lbl].tolist()[:1]
        ax.plot(angles, vals, color=color, linewidth=2.5, label=lbl)
        ax.fill(angles, vals, color=color, alpha=0.18)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(feats, fontsize=8)
    ax.set_yticklabels([])
    ax.set_title("Firma acústica de ironía vs no-ironía\n"
                 "(medianas normalizadas sobre textos duplicados)",
                 fontsize=11, pad=25)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=10)

    _savefig(OUT_DIR / "radar_firma_acustica.png", dpi=180)

    # Tabla de medianas para interpretación
    combined.columns.name = "label"
    combined.index.name   = "feature"
    combined.round(4).to_csv(OUT_DIR / "medianas_firma_acustica.csv")


# ──────────────────────────────────────────────────────────────────────────
# D. SCATTER MATRIX — features clave sobre duplicados
# ──────────────────────────────────────────────────────────────────────────

def scatter_matrix(dup_df: pd.DataFrame):
    """
    Scatter matrix de las features más relevantes (teoría + tamaño de efecto).
    Cada punto es un audio, coloreado por clase.
    """
    print("\n[D] Scatter matrix features clave")

    # Seleccionar 5-6 features más interpretables
    feats_scatter = [f for f in [
        "pitch_std", "pitch_range", "pitch_slope_end",
        "rms", "spectral_centroid", "silence_ratio",
    ] if f in dup_df.columns]

    if len(feats_scatter) < 3:
        print("  ⚠  Pocas features, omitiendo scatter matrix")
        return

    plot_df = dup_df[feats_scatter + ["label"]].dropna()
    colors  = plot_df["label"].map(COL)

    n = len(feats_scatter)
    fig, axes = plt.subplots(n, n, figsize=(3.5*n, 3.5*n))
    fig.suptitle("Scatter matrix — features prosódicas clave\n"
                 "(sobre textos idénticos con etiqueta distinta)",
                 fontsize=12)

    for i, fi in enumerate(feats_scatter):
        for j, fj in enumerate(feats_scatter):
            ax = axes[i][j]
            if i == j:
                # Diagonal: KDE por clase
                for lbl, grp in plot_df.groupby("label"):
                    vals = grp[fi].dropna()
                    if len(vals) > 5:
                        kde = stats.gaussian_kde(vals)
                        xs  = np.linspace(vals.min(), vals.max(), 100)
                        ax.plot(xs, kde(xs), color=COL[lbl], linewidth=2)
                ax.set_title(fi, fontsize=7)
            else:
                ax.scatter(plot_df[fj], plot_df[fi],
                           c=colors, s=12, alpha=0.5)
                ax.set_xlabel(fj, fontsize=7)
                ax.set_ylabel(fi, fontsize=7)
            ax.tick_params(labelsize=6)

    # Leyenda
    patches = [mpatches.Patch(color=COL[l], label=l)
               for l in ["ironia","no_ironia"]]
    fig.legend(handles=patches, loc="lower right", fontsize=9)

    _savefig(OUT_DIR / "scatter_matrix_features_clave.png", dpi=130)


# ──────────────────────────────────────────────────────────────────────────
# E. ANÁLISIS DE DIFERENCIAS POR PAR
# ──────────────────────────────────────────────────────────────────────────

def analisis_diferencias(dup_df: pd.DataFrame):
    """
    Para cada grupo (mismo texto), calcula la diferencia entre el audio
    irónico y el no-irónico: ironia_feature − no_ironia_feature.

    Si la diferencia es consistentemente positiva → el irónico tiene más
    de esa feature. Esto es más fiable que comparar medias globales porque
    controla por el contenido del texto.

    Solo funciona bien cuando hay exactamente 1 irónico y 1 no-irónico
    por grupo. Cuando hay múltiples, usa las medianas del grupo.
    """
    print("\n[E] Diferencias por par (irónico − no-irónico)")

    feats = [f for f in FEAT_FIRMA if f in dup_df.columns]
    diffs = []

    for gid, grp in dup_df.groupby("grupo_id"):
        ironia   = grp[grp["label"] == "ironia"][feats].median()
        no_iron  = grp[grp["label"] == "no_ironia"][feats].median()
        diff     = ironia - no_iron
        diff["grupo_id"] = gid
        diff["n_ironia"]    = (grp["label"] == "ironia").sum()
        diff["n_no_ironia"] = (grp["label"] == "no_ironia").sum()
        diffs.append(diff)

    if not diffs:
        print("  ⚠  No hay pares calculables")
        return

    diff_df = pd.DataFrame(diffs)
    diff_df.to_csv(OUT_DIR / "diferencias_por_par.csv", index=False)
    print(f"  Grupos analizados: {len(diff_df)}")

    # Para cada feature: ¿la diferencia es consistentemente positiva o negativa?
    resumen = []
    for feat in feats:
        if feat not in diff_df.columns:
            continue
        vals = diff_df[feat].dropna()
        pct_pos  = (vals > 0).mean()    # % de pares donde irónico > no-irónico
        media    = vals.mean()
        mediana  = vals.median()
        _, p_wil = stats.wilcoxon(vals) if len(vals) >= 10 else (None, np.nan)
        resumen.append({
            "feature":      feat,
            "media_diff":   round(media, 4),
            "mediana_diff": round(mediana, 4),
            "pct_ironia_mayor": round(pct_pos * 100, 1),
            "p_wilcoxon":   round(p_wil, 5) if not np.isnan(p_wil) else np.nan,
            "consistente":  "↑ ironia" if pct_pos > 0.65 and media > 0
                            else ("↓ ironia" if pct_pos < 0.35 and media < 0
                                  else "ambiguo"),
        })

    resumen_df = pd.DataFrame(resumen).sort_values(
        "pct_ironia_mayor", ascending=False)
    resumen_df.to_csv(OUT_DIR / "resumen_diferencias.csv", index=False)
    print("\n  Diferencias irónico − no-irónico por feature:")
    print(resumen_df.to_string(index=False))

    # ── Gráfico: distribución de diferencias para cada feature ────────────
    feats_plot = resumen_df["feature"].tolist()[:9]   # máx 9
    n = len(feats_plot)
    ncols = 3; nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(5*ncols, 4*nrows), squeeze=False)
    fig.suptitle("Distribución de diferencias por par\n"
                 "(irónico − no-irónico, mismo texto)\n"
                 "  Línea roja = 0  |  > 0 → irónico tiene más de esa feature",
                 fontsize=11)

    for idx, feat in enumerate(feats_plot):
        ax   = axes[idx // ncols][idx % ncols]
        vals = diff_df[feat].dropna()

        # Color según dirección consistente
        row   = resumen_df[resumen_df["feature"] == feat].iloc[0]
        color = COL["ironia"]    if row["consistente"] == "↑ ironia" \
                else COL["no_ironia"] if row["consistente"] == "↓ ironia" \
                else "gray"

        ax.hist(vals, bins=25, color=color, alpha=0.75, edgecolor="white")
        ax.axvline(0, color="red", linewidth=1.5, linestyle="--")
        ax.axvline(vals.median(), color="black", linewidth=1.5,
                   linestyle="-", label=f"mediana={vals.median():.3f}")

        pct = row["pct_ironia_mayor"]
        sig = "✓" if not np.isnan(row["p_wilcoxon"]) \
                      and row["p_wilcoxon"] < 0.05 else ""
        ax.set_title(f"{feat}\n{pct}% pares: irón>no-irón  {sig}", fontsize=9)
        ax.legend(fontsize=7)

    for idx in range(n, nrows*ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    _savefig(OUT_DIR / "distribuciones_diferencias.png")

    # ── Barplot resumen: % de pares donde irónico > no-irónico ───────────
    fig, ax = plt.subplots(figsize=(9, 5))
    resumen_sorted = resumen_df.sort_values("pct_ironia_mayor", ascending=True)
    colors = [COL["ironia"]    if v > 65 else
              COL["no_ironia"] if v < 35 else "gray"
              for v in resumen_sorted["pct_ironia_mayor"]]
    ax.barh(resumen_sorted["feature"], resumen_sorted["pct_ironia_mayor"],
            color=colors, alpha=0.85, edgecolor="white")
    ax.axvline(50, color="black", linewidth=1, linestyle="--", label="50% (azar)")
    ax.axvline(65, color=COL["ironia"], linewidth=0.8, linestyle=":",
               label="65% (consistentemente ↑ ironia)")
    ax.axvline(35, color=COL["no_ironia"], linewidth=0.8, linestyle=":",
               label="35% (consistentemente ↑ no_ironia)")
    ax.set_xlabel("% de pares donde el audio irónico tiene un valor MAYOR")
    ax.set_title("¿En qué features acústicas el irónico supera al no-irónico?\n"
                 "(controlado por texto idéntico)")
    ax.legend(fontsize=8)
    ax.set_xlim(0, 100)
    _savefig(OUT_DIR / "pct_ironia_mayor_por_feature.png")

    return resumen_df


# ──────────────────────────────────────────────────────────────────────────
# F. RANKING DE FEATURES (Mann-Whitney sobre duplicados)
# ──────────────────────────────────────────────────────────────────────────

def ranking_features(dup_df: pd.DataFrame):
    """
    Mann-Whitney U sobre todos los features numéricos, restringido
    a los duplicados. Esto da el ranking de discriminabilidad
    controlando por el contenido textual.
    """
    print("\n[F] Ranking de features discriminativas (Mann-Whitney sobre duplicados)")

    num_cols = dup_df.select_dtypes(include=np.number).columns.tolist()
    excl     = {"label_id", "grupo_id"}
    num_cols = [c for c in num_cols if c not in excl
                and dup_df[c].notna().sum() > 10]

    rows = []
    for col in num_cols:
        p, eff = _mannwhitney(
            dup_df.loc[dup_df["label"]=="ironia",    col],
            dup_df.loc[dup_df["label"]=="no_ironia", col],
        )
        media_i  = dup_df.loc[dup_df["label"]=="ironia",    col].median()
        media_ni = dup_df.loc[dup_df["label"]=="no_ironia", col].median()
        rows.append({
            "feature":          col,
            "effect_size":      eff,
            "p-value":          p,
            "mediana_ironia":   round(media_i, 4),
            "mediana_no_ironia":round(media_ni, 4),
            "direccion":        "↑ ironia" if media_i > media_ni else "↓ ironia",
            "sig_0.05":         "✓" if (p is not np.nan and
                                        not np.isnan(p) and p < 0.05) else "✗",
        })

    rank_df = pd.DataFrame(rows).sort_values("effect_size", ascending=False)
    rank_df.to_csv(OUT_DIR / "ranking_features_duplicados.csv", index=False)

    print("\n  Top-20 features más discriminativas en textos duplicados:")
    print(rank_df.head(20).to_string(index=False))

    # Barplot top-20
    top = rank_df.head(20)
    colors = [COL["ironia"] if d == "↑ ironia" else COL["no_ironia"]
              for d in top["direccion"]]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top["feature"][::-1], top["effect_size"][::-1],
            color=colors[::-1], alpha=0.85, edgecolor="white")
    ax.axvline(0.1, color="gray", linewidth=0.8, linestyle="--",
               label="efecto pequeño (0.1)")
    ax.axvline(0.3, color="black", linewidth=0.8, linestyle="--",
               label="efecto medio (0.3)")
    ax.set_xlabel("Effect size (rank-biserial correlation)")
    ax.set_title("Ranking features acústicas en textos duplicados\n"
                 "(rojo=↑ en ironia, azul=↑ en no-ironia)")

    patches = [mpatches.Patch(color=COL["ironia"],    label="↑ en ironia"),
               mpatches.Patch(color=COL["no_ironia"], label="↑ en no-ironia")]
    ax.legend(handles=patches + [
        mpatches.Patch(color="gray", label="efecto pequeño (0.1)"),
    ], fontsize=8)
    _savefig(OUT_DIR / "ranking_effect_size_duplicados.png")

    # Resumen interpretativo
    sig_i  = rank_df[(rank_df["sig_0.05"]=="✓") & (rank_df["direccion"]=="↑ ironia")]
    sig_ni = rank_df[(rank_df["sig_0.05"]=="✓") & (rank_df["direccion"]=="↓ ironia")]
    print(f"\n  Features significativamente MAYORES en ironia   : {len(sig_i)}")
    if len(sig_i): print("   ", sig_i["feature"].tolist())
    print(f"  Features significativamente MAYORES en no_ironia: {len(sig_ni)}")
    if len(sig_ni): print("   ", sig_ni["feature"].tolist())

    return rank_df


# ──────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="EDA acústico sobre pares texto-idéntico con distinta etiqueta")
    parser.add_argument("--min-jaccard", type=float, default=1.0,
                        help="Umbral similitud (1.0=exacto, 0.9=casi idéntico)")
    args = parser.parse_args()

    # Cargar parquet con features + transcripcion + label
    if not PARQUET_TR.exists():
        raise FileNotFoundError(
            f"No encontrado: {PARQUET_TR}\n"
            "Ejecuta primero: python 01a_extract_audio_features.py")

    print(f"Cargando {PARQUET_TR}…")
    feat_df = pd.read_parquet(PARQUET_TR)

    if "transcripcion" not in feat_df.columns:
        raise ValueError(
            "El parquet no tiene columna 'transcripcion'.\n"
            "Verifica que 01a_extract_audio_features.py hace el merge con el CSV.")

    if "label" not in feat_df.columns:
        raise ValueError("El parquet no tiene columna 'label'.")

    print(f"Total audios cargados: {len(feat_df)}")
    print(f"Clases: {feat_df['label'].value_counts().to_dict()}")

    # ── Pipeline ──────────────────────────────────────────────────────────
    dup_df    = identificar_duplicados(feat_df)
    violin_plots(dup_df)
    radar_chart(dup_df)
    scatter_matrix(dup_df)
    resumen   = analisis_diferencias(dup_df)
    rank_df   = ranking_features(dup_df)

    print(f"\n{'='*60}")
    print(f"  ✓ EDA duplicados completado")
    print(f"  Resultados en: {OUT_DIR}")
    print(f"{'='*60}")
    print("\n  Ficheros generados:")
    for f in sorted(OUT_DIR.iterdir()):
        print(f"    {f.name}")

    # ── Interpretación rápida ─────────────────────────────────────────────
    if resumen is not None and len(resumen):
        print("\n  INTERPRETACIÓN RÁPIDA:")
        print("  Features donde el audio IRÓNICO es consistentemente mayor:")
        up = resumen[resumen["consistente"] == "↑ ironia"]
        for _, r in up.iterrows():
            print(f"    {r['feature']:30s}  "
                  f"{r['pct_ironia_mayor']:.0f}% pares  "
                  f"mediana_diff={r['mediana_diff']:+.4f}")
        print("\n  Features donde el audio NO-IRÓNICO es consistentemente mayor:")
        down = resumen[resumen["consistente"] == "↓ ironia"]
        for _, r in down.iterrows():
            print(f"    {r['feature']:30s}  "
                  f"{r['pct_ironia_mayor']:.0f}% pares  "
                  f"mediana_diff={r['mediana_diff']:+.4f}")
