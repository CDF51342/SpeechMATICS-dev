"""
01c_eda_audio.py — EDA completo de audio leyendo los parquets de 01a.

Requiere haber ejecutado antes:
    python 01a_extract_audio_features.py

Lee:
    data/cache/EDA/audio_features_train.parquet
    data/cache/EDA/audio_features_test.parquet

Guarda todo en results/EDA/audio/<seccion>/

Secciones:
  1. temporal/     — duración, RMS, ZCR, silence_ratio por clase
  2. pitch/        — F0 stats, variación, pendiente final, voiced_ratio
  3. espectral/    — centroid, rolloff, bandwidth, flatness, MFCCs
  4. ritmo/        — tempo, onset strength
  5. correlacion/  — correlación features vs label, matriz de correlación
  6. shift/        — comparación distribuciones train vs test (distributional shift)

Uso:
    python 01c_eda_audio.py
    python 01c_eda_audio.py --no-shift   # omitir sección de shift train/test
"""
import argparse, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# ── Rutas ───────────────────────────────────────────────────────────────────
CACHE_EDA   = Path("data/cache/EDA")
EDA_AUDIO   = Path("results/EDA/audio")
PARQUET_TR  = CACHE_EDA / "audio_features_train.parquet"
PARQUET_TE  = CACHE_EDA / "audio_features_test.parquet"

DIR = {
    "temporal":    EDA_AUDIO / "temporal",
    "pitch":       EDA_AUDIO / "pitch",
    "espectral":   EDA_AUDIO / "espectral",
    "ritmo":       EDA_AUDIO / "ritmo",
    "correlacion": EDA_AUDIO / "correlacion",
    "shift":       EDA_AUDIO / "shift_train_test",
}
for d in DIR.values():
    d.mkdir(parents=True, exist_ok=True)

COL = {"ironia": "#e74c3c", "no_ironia": "#2980b9"}

# ──────────────────────────────────────────────────────────────────────────
# UTILIDADES
# ──────────────────────────────────────────────────────────────────────────

def _savefig(path: Path, dpi: int = 150):
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"    → {path.relative_to(EDA_AUDIO)}")


def _hist_por_clase(df, col, ax, title, xlabel, bins=35):
    """Histograma solapado por clase sobre un Axes dado."""
    for lbl, grp in df.groupby("label"):
        ax.hist(grp[col].dropna(), bins=bins, alpha=0.6,
                label=lbl, color=COL.get(lbl, "gray"), density=True)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel("Densidad")
    ax.legend(fontsize=8)


def _boxplot_por_clase(df, cols, titles, out_path, suptitle=""):
    """Boxplots 2×N para una lista de columnas."""
    n = len(cols)
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(ncols*4, nrows*4), squeeze=False)
    for idx, (col, title) in enumerate(zip(cols, titles)):
        ax = axes[idx // ncols][idx % ncols]
        data  = [df.loc[df["label"]==l, col].dropna()
                 for l in ["ironia","no_ironia"]]
        bp = ax.boxplot(data, patch_artist=True, notch=False,
                        labels=["ironia","no_ironia"])
        for patch, lbl in zip(bp["boxes"], ["ironia","no_ironia"]):
            patch.set_facecolor(COL.get(lbl,"gray"))
            patch.set_alpha(0.7)
        ax.set_title(title, fontsize=9)
    # Ocultar ejes vacíos
    for idx in range(len(cols), nrows*ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    _savefig(out_path)


def _test_mannwhitney(df, col):
    """Mann-Whitney U test entre clases. Devuelve (U, p, effect_size_r)."""
    a = df.loc[df["label"]=="ironia",    col].dropna()
    b = df.loc[df["label"]=="no_ironia", col].dropna()
    if len(a) < 5 or len(b) < 5:
        return np.nan, np.nan, np.nan
    U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    n = len(a) + len(b)
    r = U / (len(a) * len(b))   # rank-biserial correlation (effect size)
    return round(U, 1), round(p, 5), round(abs(r - 0.5) * 2, 4)


# ──────────────────────────────────────────────────────────────────────────
# CARGA
# ──────────────────────────────────────────────────────────────────────────

def _load():
    if not PARQUET_TR.exists():
        raise FileNotFoundError(
            f"No encontrado: {PARQUET_TR}\n"
            "Ejecuta primero: python 01a_extract_audio_features.py")
    tr = pd.read_parquet(PARQUET_TR)
    te = pd.read_parquet(PARQUET_TE) if PARQUET_TE.exists() else None
    print(f"  Train features: {len(tr)} audios  |  columnas: {len(tr.columns)}")
    if te is not None:
        print(f"  Test  features: {len(te)} audios")
    return tr, te


# ──────────────────────────────────────────────────────────────────────────
# 1. TEMPORAL
# ──────────────────────────────────────────────────────────────────────────

def sec_temporal(df: pd.DataFrame):
    print("\n[1] Features temporales")

    cols   = ["duracion_s", "rms", "zcr", "silence_ratio"]
    titles = ["Duración (s)", "Energía RMS", "ZCR (cruces por cero)",
              "Ratio de silencio"]

    # Estadísticas descriptivas por clase
    stats_df = df.groupby("label")[cols].describe().round(4)
    stats_df.to_csv(DIR["temporal"] / "stats_temporal.csv")
    print(stats_df.to_string())

    # Histogramas solapados
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    for ax, col, title in zip(axes, cols, titles):
        _hist_por_clase(df, col, ax, title, col)
    fig.suptitle("Features temporales por clase", fontsize=13)
    _savefig(DIR["temporal"] / "histogramas_temporales.png")

    # Boxplots
    _boxplot_por_clase(df, cols, titles,
                        DIR["temporal"] / "boxplots_temporales.png",
                        "Boxplot features temporales por clase")

    # Tests estadísticos
    rows = []
    for col in cols:
        U, p, eff = _test_mannwhitney(df, col)
        rows.append({"feature": col, "Mann-Whitney U": U, "p-value": p,
                     "effect_size": eff,
                     "significativo": "✓" if p is not np.nan and p < 0.05 else "✗"})
    test_df = pd.DataFrame(rows)
    test_df.to_csv(DIR["temporal"] / "mannwhitney_temporal.csv", index=False)
    print("\n  Mann-Whitney temporal:")
    print(test_df.to_string(index=False))

    # Scatter duración vs RMS coloreado por clase
    fig, ax = plt.subplots(figsize=(7, 5))
    for lbl, grp in df.groupby("label"):
        ax.scatter(grp["duracion_s"], grp["rms"], alpha=0.4, s=15,
                   label=lbl, color=COL.get(lbl,"gray"))
    ax.set_xlabel("Duración (s)"); ax.set_ylabel("RMS")
    ax.set_title("Duración vs Energía RMS por clase")
    ax.legend()
    _savefig(DIR["temporal"] / "scatter_duracion_rms.png")


# ──────────────────────────────────────────────────────────────────────────
# 2. PITCH / PROSODIA
# ──────────────────────────────────────────────────────────────────────────

def sec_pitch(df: pd.DataFrame):
    print("\n[2] Pitch y prosodia")

    cols   = ["pitch_mean", "pitch_median", "pitch_std",
               "pitch_range", "voiced_ratio", "pitch_slope_end"]
    titles = ["F0 media (Hz)", "F0 mediana (Hz)", "F0 desv. típica",
               "F0 rango (Hz)", "Ratio voiced", "Pendiente F0 final"]

    stats_df = df.groupby("label")[cols].describe().round(4)
    stats_df.to_csv(DIR["pitch"] / "stats_pitch.csv")
    print(stats_df.to_string())

    # Histogramas
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for ax, col, title in zip(axes, cols, titles):
        _hist_por_clase(df, col, ax, title, col)
    fig.suptitle("Features de pitch/prosodia por clase", fontsize=13)
    _savefig(DIR["pitch"] / "histogramas_pitch.png")

    # Boxplots
    _boxplot_por_clase(df, cols, titles,
                        DIR["pitch"] / "boxplots_pitch.png",
                        "Boxplot pitch por clase")

    # Tests estadísticos
    rows = []
    for col in cols:
        U, p, eff = _test_mannwhitney(df, col)
        rows.append({"feature": col, "p-value": p, "effect_size": eff,
                     "significativo": "✓" if p is not np.nan and p < 0.05 else "✗"})
    test_df = pd.DataFrame(rows).sort_values("effect_size", ascending=False)
    test_df.to_csv(DIR["pitch"] / "mannwhitney_pitch.csv", index=False)
    print("\n  Mann-Whitney pitch (ordenado por effect size):")
    print(test_df.to_string(index=False))

    # Scatter pitch_mean vs pitch_std
    fig, ax = plt.subplots(figsize=(7, 5))
    for lbl, grp in df.groupby("label"):
        ax.scatter(grp["pitch_mean"], grp["pitch_std"], alpha=0.4, s=15,
                   label=lbl, color=COL.get(lbl,"gray"))
    ax.set_xlabel("F0 media (Hz)"); ax.set_ylabel("F0 std (Hz)")
    ax.set_title("Tono medio vs Variación de tono por clase\n"
                 "(más variación = más inflexión = señal de ironía)")
    ax.legend()
    _savefig(DIR["pitch"] / "scatter_pitch_mean_std.png")

    # Distribución de pitch_slope_end (clave para ironía)
    fig, ax = plt.subplots(figsize=(8, 4))
    for lbl, grp in df.groupby("label"):
        ax.hist(grp["pitch_slope_end"].dropna(), bins=40, alpha=0.6,
                label=lbl, color=COL.get(lbl,"gray"), density=True)
    ax.axvline(0, color="black", linewidth=1, linestyle="--", label="neutral")
    ax.set_title("Pendiente del pitch en el último 20% del audio\n"
                 "(+ = voz sube al final,  − = voz baja al final)")
    ax.set_xlabel("Hz/frame"); ax.legend()
    _savefig(DIR["pitch"] / "pitch_slope_end_distribucion.png")


# ──────────────────────────────────────────────────────────────────────────
# 3. ESPECTRAL + MFCCs
# ──────────────────────────────────────────────────────────────────────────

def sec_espectral(df: pd.DataFrame):
    print("\n[3] Features espectrales y MFCCs")

    # ── Métricas espectrales globales ─────────────────────────────────────
    spec_cols   = ["spectral_centroid", "spectral_rolloff",
                   "spectral_bandwidth", "spectral_flatness"]
    spec_titles = ["Centroide espectral (Hz)", "Rolloff espectral (Hz)",
                   "Ancho de banda espectral", "Flatness espectral"]

    stats_spec = df.groupby("label")[spec_cols].describe().round(4)
    stats_spec.to_csv(DIR["espectral"] / "stats_espectrales.csv")
    print(stats_spec.to_string())

    _boxplot_por_clase(df, spec_cols, spec_titles,
                        DIR["espectral"] / "boxplots_espectrales.png",
                        "Features espectrales por clase")

    # Tests
    rows = []
    for col in spec_cols:
        _, p, eff = _test_mannwhitney(df, col)
        rows.append({"feature": col, "p-value": p, "effect_size": eff})
    pd.DataFrame(rows).to_csv(DIR["espectral"] / "mannwhitney_espectral.csv",
                               index=False)

    # ── MFCCs: perfil medio por clase ────────────────────────────────────
    mfcc_cols = [f"mfcc_{j}" for j in range(1, 14)]
    available = [c for c in mfcc_cols if c in df.columns]

    fig, ax = plt.subplots(figsize=(10, 4))
    for lbl, grp in df.groupby("label"):
        means = grp[available].mean()
        stds  = grp[available].std()
        x = range(1, len(available)+1)
        ax.plot(x, means.values, marker="o", label=lbl,
                color=COL.get(lbl,"gray"), linewidth=2)
        ax.fill_between(x, means - stds, means + stds,
                         alpha=0.15, color=COL.get(lbl,"gray"))
    ax.set_xticks(range(1, len(available)+1))
    ax.set_xlabel("Coeficiente MFCC"); ax.set_ylabel("Valor medio ± std")
    ax.set_title("Perfil MFCC por clase (media ± 1 std)")
    ax.legend(); ax.grid(alpha=0.3)
    _savefig(DIR["espectral"] / "mfcc_perfil_por_clase.png")

    # ── Heatmap MFCCs medios ─────────────────────────────────────────────
    heat = pd.DataFrame({
        lbl: df.loc[df["label"]==lbl, available].mean()
        for lbl in ["ironia","no_ironia"]
    }, index=[c.replace("mfcc_","MFCC ") for c in available])
    fig, ax = plt.subplots(figsize=(5, 7))
    sns.heatmap(heat, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, ax=ax, linewidths=0.5)
    ax.set_title("MFCCs medios por clase")
    _savefig(DIR["espectral"] / "heatmap_mfcc_clases.png")

    # ── Delta-MFCCs: dinamismo por clase ─────────────────────────────────
    delta_cols = [f"delta_mfcc_{j}" for j in range(1, 14)
                  if f"delta_mfcc_{j}" in df.columns]
    if delta_cols:
        fig, ax = plt.subplots(figsize=(10, 4))
        for lbl, grp in df.groupby("label"):
            means = grp[delta_cols].mean()
            ax.plot(range(1, len(delta_cols)+1), means.values,
                    marker="s", label=lbl, color=COL.get(lbl,"gray"))
        ax.set_xticks(range(1, len(delta_cols)+1))
        ax.set_xlabel("Coeficiente Delta-MFCC")
        ax.set_ylabel("Valor medio")
        ax.set_title("Delta-MFCCs medios por clase\n"
                     "(mide velocidad de cambio espectral — dinamismo articulatorio)")
        ax.legend(); ax.grid(alpha=0.3)
        _savefig(DIR["espectral"] / "delta_mfcc_por_clase.png")

    # ── Mann-Whitney sobre MFCCs ─────────────────────────────────────────
    rows = []
    for col in available:
        _, p, eff = _test_mannwhitney(df, col)
        rows.append({"mfcc": col, "p-value": p, "effect_size": eff,
                     "sig": "✓" if p is not np.nan and p < 0.05 else "✗"})
    mfcc_tests = pd.DataFrame(rows).sort_values("effect_size", ascending=False)
    mfcc_tests.to_csv(DIR["espectral"] / "mannwhitney_mfcc.csv", index=False)
    print(f"\n  MFCCs significativos (p<0.05): "
          f"{(mfcc_tests['sig']=='✓').sum()}/{len(mfcc_tests)}")

    # Barplot de effect size por MFCC
    fig, ax = plt.subplots(figsize=(8, 4))
    mfcc_tests_sorted = mfcc_tests.sort_values("mfcc")
    colors = [COL["ironia"] if v > 0.1 else "lightgray"
              for v in mfcc_tests_sorted["effect_size"]]
    ax.bar(mfcc_tests_sorted["mfcc"].str.replace("mfcc_",""),
           mfcc_tests_sorted["effect_size"],
           color=colors, edgecolor="white", alpha=0.85)
    ax.axhline(0.1, color="black", linestyle="--", linewidth=0.8,
               label="umbral efecto pequeño")
    ax.set_xlabel("Coeficiente MFCC"); ax.set_ylabel("Effect size (rank-biserial)")
    ax.set_title("Effect size Mann-Whitney por coeficiente MFCC")
    ax.legend(fontsize=8)
    _savefig(DIR["espectral"] / "mfcc_effect_size.png")


# ──────────────────────────────────────────────────────────────────────────
# 4. RITMO
# ──────────────────────────────────────────────────────────────────────────

def sec_ritmo(df: pd.DataFrame):
    print("\n[4] Features de ritmo")

    cols   = ["tempo_bpm", "onset_strength_mean", "onset_strength_std"]
    titles = ["Tempo (BPM)", "Onset strength media", "Onset strength std"]
    avail  = [c for c in cols if c in df.columns]
    ttls   = [t for c, t in zip(cols, titles) if c in df.columns]

    if not avail:
        print("  ⚠  Columnas de ritmo no disponibles en el parquet")
        return

    stats_df = df.groupby("label")[avail].describe().round(4)
    stats_df.to_csv(DIR["ritmo"] / "stats_ritmo.csv")
    print(stats_df.to_string())

    fig, axes = plt.subplots(1, len(avail), figsize=(5*len(avail), 4))
    if len(avail) == 1:
        axes = [axes]
    for ax, col, title in zip(axes, avail, ttls):
        _hist_por_clase(df, col, ax, title, col)
    fig.suptitle("Features de ritmo/habla por clase", fontsize=13)
    _savefig(DIR["ritmo"] / "histogramas_ritmo.png")

    rows = []
    for col in avail:
        _, p, eff = _test_mannwhitney(df, col)
        rows.append({"feature": col, "p-value": p, "effect_size": eff,
                     "sig": "✓" if p is not np.nan and p < 0.05 else "✗"})
    pd.DataFrame(rows).to_csv(DIR["ritmo"] / "mannwhitney_ritmo.csv", index=False)

    # Scatter tempo vs onset_strength si ambos disponibles
    if "tempo_bpm" in df.columns and "onset_strength_mean" in df.columns:
        fig, ax = plt.subplots(figsize=(7, 5))
        for lbl, grp in df.groupby("label"):
            ax.scatter(grp["tempo_bpm"], grp["onset_strength_mean"],
                       alpha=0.4, s=15, label=lbl, color=COL.get(lbl,"gray"))
        ax.set_xlabel("Tempo (BPM)"); ax.set_ylabel("Onset strength media")
        ax.set_title("Tempo vs Energía de onset por clase\n"
                     "(onset strength ≈ fuerza de los golpes de voz)")
        ax.legend()
        _savefig(DIR["ritmo"] / "scatter_tempo_onset.png")


# ──────────────────────────────────────────────────────────────────────────
# 5. CORRELACIÓN CON LA LABEL
# ──────────────────────────────────────────────────────────────────────────

def sec_correlacion(df: pd.DataFrame):
    print("\n[5] Correlación features vs label")

    # Columnas numéricas con suficientes valores
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    excl     = {"label_id", "error"}
    num_cols = [c for c in num_cols if c not in excl
                and df[c].notna().sum() > 50]

    df_num = df[num_cols + ["label_id"]].dropna(subset=["label_id"])

    # Point-biserial correlation de cada feature con label_id
    rows = []
    for col in num_cols:
        valid = df_num[[col,"label_id"]].dropna()
        if len(valid) < 20: continue
        r, p = stats.pointbiserialr(valid["label_id"], valid[col])
        rows.append({"feature": col, "corr_pbiserial": round(r, 4),
                     "p-value": round(p, 5),
                     "|corr|": round(abs(r), 4)})

    corr_df = pd.DataFrame(rows).sort_values("|corr|", ascending=False)
    corr_df.to_csv(DIR["correlacion"] / "correlacion_con_label.csv", index=False)
    print("  Top-15 features más correlacionadas con label:")
    print(corr_df.head(15).to_string(index=False))

    # Barplot top-20 correlaciones
    top = corr_df.head(20)
    colors = [COL["ironia"] if v > 0 else COL["no_ironia"]
              for v in top["corr_pbiserial"]]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["feature"][::-1], top["corr_pbiserial"][::-1],
            color=colors[::-1], alpha=0.85, edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Correlación point-biserial con label\n(+ → más en ironia, − → más en no_ironia)")
    ax.set_title("Top-20 features más correlacionadas con la clase")
    _savefig(DIR["correlacion"] / "top20_correlacion_label.png")

    # Matriz de correlación entre top features
    top_feats = corr_df.head(15)["feature"].tolist()
    corr_mat  = df_num[top_feats].corr()
    fig, ax   = plt.subplots(figsize=(10, 9))
    mask = np.triu(np.ones_like(corr_mat, dtype=bool))
    sns.heatmap(corr_mat, mask=mask, annot=True, fmt=".2f",
                cmap="coolwarm", center=0, ax=ax,
                linewidths=0.4, annot_kws={"size": 7})
    ax.set_title("Matriz de correlación — top features acústicos")
    _savefig(DIR["correlacion"] / "matriz_correlacion_features.png")


# ──────────────────────────────────────────────────────────────────────────
# 6. DISTRIBUTIONAL SHIFT TRAIN vs TEST
# ──────────────────────────────────────────────────────────────────────────

def sec_shift(df_tr: pd.DataFrame, df_te: pd.DataFrame):
    """
    Compara la distribución de cada feature entre train y test.
    Si hay shift grande, el modelo puede generalizar mal.
    Usa KS test (Kolmogorov-Smirnov) para detectar diferencias significativas.
    """
    print("\n[6] Distributional shift train vs test")

    num_cols = df_tr.select_dtypes(include=np.number).columns.tolist()
    num_cols = [c for c in num_cols
                if c not in {"label_id","error"}
                and c in df_te.columns
                and df_tr[c].notna().sum() > 20
                and df_te[c].notna().sum() > 20]

    rows = []
    for col in num_cols:
        a = df_tr[col].dropna()
        b = df_te[col].dropna()
        stat, p = stats.ks_2samp(a, b)
        rows.append({
            "feature":       col,
            "KS_stat":       round(stat, 4),
            "p-value":       round(p, 5),
            "mean_train":    round(a.mean(), 4),
            "mean_test":     round(b.mean(), 4),
            "mean_diff":     round(abs(a.mean() - b.mean()), 4),
            "shift":         "⚠ ALTO" if stat > 0.2 and p < 0.05
                             else ("medio" if stat > 0.1 and p < 0.05
                                   else "bajo"),
        })

    shift_df = pd.DataFrame(rows).sort_values("KS_stat", ascending=False)
    shift_df.to_csv(DIR["shift"] / "ks_shift_train_test.csv", index=False)

    n_alto  = (shift_df["shift"] == "⚠ ALTO").sum()
    n_medio = (shift_df["shift"] == "medio").sum()
    print(f"  Features con shift ALTO : {n_alto}")
    print(f"  Features con shift medio: {n_medio}")
    print("\n  Top-10 features con mayor shift:")
    print(shift_df.head(10)[["feature","KS_stat","p-value",
                              "mean_train","mean_test","shift"]].to_string(index=False))

    # Barplot KS stats
    top_shift = shift_df.head(20)
    colors = ["#c0392b" if s == "⚠ ALTO" else
              "#e67e22" if s == "medio" else "#27ae60"
              for s in top_shift["shift"]]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top_shift["feature"][::-1], top_shift["KS_stat"][::-1],
            color=colors[::-1], alpha=0.9, edgecolor="white")
    ax.axvline(0.2, color="red", linewidth=1, linestyle="--",
               label="umbral shift alto (0.2)")
    ax.axvline(0.1, color="orange", linewidth=1, linestyle="--",
               label="umbral shift medio (0.1)")
    ax.set_xlabel("KS statistic (0=idéntico, 1=totalmente distinto)")
    ax.set_title("Distributional shift train vs test por feature")
    ax.legend(fontsize=8)
    _savefig(DIR["shift"] / "ks_shift_barplot.png")

    # Distribuciones superpuestas para features con alto shift
    altos = shift_df[shift_df["shift"] == "⚠ ALTO"]["feature"].tolist()[:6]
    if altos:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8), squeeze=False)
        axes = axes.flatten()
        for ax, col in zip(axes, altos):
            ax.hist(df_tr[col].dropna(), bins=30, alpha=0.6,
                    label="train", color="#2980b9", density=True)
            ax.hist(df_te[col].dropna(), bins=30, alpha=0.6,
                    label="test", color="#e74c3c", density=True)
            ks = shift_df.loc[shift_df["feature"]==col,"KS_stat"].values[0]
            ax.set_title(f"{col}\n(KS={ks})", fontsize=9)
            ax.legend(fontsize=8)
        for ax in axes[len(altos):]:
            ax.axis("off")
        fig.suptitle("Features con mayor shift train→test", fontsize=12)
        _savefig(DIR["shift"] / "distribuciones_alto_shift.png")


# ──────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EDA Audio — IberLEF 2026")
    parser.add_argument("--no-shift", action="store_true",
                        help="Omitir sección de distributional shift")
    args = parser.parse_args()

    df_tr, df_te = _load()

    # Asegurar que label está disponible en train
    if "label" not in df_tr.columns:
        raise ValueError("El parquet de train no tiene columna 'label'. "
                         "Ejecuta 01a con el CSV de train etiquetado.")

    print(f"\n  Clases train: {df_tr['label'].value_counts().to_dict()}")
    print(f"  Features con NaN: "
          f"{df_tr.isna().any(axis=1).sum()} audios tienen algún NaN")

    sec_temporal(df_tr)
    sec_pitch(df_tr)
    sec_espectral(df_tr)
    sec_ritmo(df_tr)
    sec_correlacion(df_tr)

    if not args.no_shift and df_te is not None:
        sec_shift(df_tr, df_te)
    elif df_te is None:
        print("\n  (Parquet de test no disponible, omitiendo sección shift)")

    print(f"\n✓ EDA audio completado. Resultados en: {EDA_AUDIO}")
    print("  Estructura:")
    for d in sorted(EDA_AUDIO.rglob("*")):
        if d.is_file():
            print(f"    {d.relative_to(EDA_AUDIO)}")
