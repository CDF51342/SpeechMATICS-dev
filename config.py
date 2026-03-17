"""
config.py — Rutas, constantes y utilidades compartidas entre todos los scripts.
"""
import os, warnings, random, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # sin GUI, guarda siempre a fichero
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    classification_report, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
)

warnings.filterwarnings("ignore")

# ── Semilla global ─────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── Rutas ──────────────────────────────────────────────────────────────────
TRAIN_CSV   = Path("data/train/corpus_ironia_iberlef2026_train.csv")
TRAIN_AUDIO = Path("data/train/audios")
TEST_CSV    = Path("data/test/corpus_ironia_iberlef2026_test.csv")
TEST_AUDIO  = Path("data/test/audios")

OUT_DIR     = Path("outputs");   OUT_DIR.mkdir(exist_ok=True)
MODEL_DIR   = Path("models");    MODEL_DIR.mkdir(exist_ok=True)
CACHE_DIR   = Path("data/cache"); CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ── Etiquetas ──────────────────────────────────────────────────────────────
# Mapeo interno: las etiquetas del CSV de train son "ironia"/"no_ironia"
# Las predicciones de test se entregan como "ironia"/"no_ironia"
LABEL2ID = {"ironia": 1, "no_ironia": 0}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# Conversión final para el CSV de entrega
SUBMIT_LABEL = {"ironia": "ironia", "no_ironia": "no_ironia"}

def id_to_submit(label_id: int) -> str:
    """int 0/1  →  'no_ironia' / 'ironia'"""
    return "ironia" if label_id == 1 else "no_ironia"


# ── Preprocesado texto ─────────────────────────────────────────────────────
def preprocess_text(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    # Conservar puntuación expresiva (señal de ironía)
    return text


# ── Carga de datos ─────────────────────────────────────────────────────────
def load_data():
    train_df = pd.read_csv(TRAIN_CSV)
    test_df  = pd.read_csv(TEST_CSV)
    train_df["texto_clean"] = train_df["transcripcion"].apply(preprocess_text)
    test_df["texto_clean"]  = test_df["transcripcion"].apply(preprocess_text)
    train_df["label_id"]    = train_df["label"].map(LABEL2ID)
    return train_df, test_df


# ── Evaluación ─────────────────────────────────────────────────────────────
def evaluate(y_true, y_pred, model_name: str = "modelo", save: bool = True):
    f1_macro = f1_score(y_true, y_pred, average="macro")
    print(f"\n{'─'*50}")
    print(f"  {model_name}  —  F1-macro (val): {f1_macro:.4f}")
    print(f"{'─'*50}")
    print(classification_report(y_true, y_pred,
                                 target_names=["no_ironia (0)", "ironia (1)"]))

    if save:
        cm   = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(cm,
                                      display_labels=["no_ironia", "ironia"])
        fig, ax = plt.subplots(figsize=(5, 4))
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"Matriz de confusión — {model_name}\nF1-macro={f1_macro:.4f}")
        plt.tight_layout()
        safe = model_name.replace(" ", "_").replace("/", "-")
        fpath = OUT_DIR / f"cm_{safe}.png"
        plt.savefig(fpath, dpi=150)
        plt.close()
        print(f"  → Matriz guardada: {fpath}")

    return f1_macro
