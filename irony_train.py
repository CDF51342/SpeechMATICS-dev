"""
=============================================================
  IberLEF 2026 — Detección de Ironía en Español
  Pipeline: Tarea 1 (texto) + Tarea 2 (texto + audio)
=============================================================
Estructura esperada:
    data/train/train/corpus_ironia_iberlef2026_train.csv
    data/train/train/audios/<id>.flac
    data/train/test/corpus_ironia_iberlef2026_test.csv
    data/train/test/audios/<id>.flac

Columnas CSV train : id, transcripcion, label  (ironia / no_ironia)
Columnas CSV test  : id, transcripcion
"""

# ─────────────────────────────────────────────
# 0. IMPORTS
# ─────────────────────────────────────────────
import os, warnings, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED); np.random.seed(SEED)

# ─────────────────────────────────────────────
# 1. RUTAS
# ─────────────────────────────────────────────
TRAIN_CSV  = Path("data/train/train/corpus_ironia_iberlef2026_train.csv")
TRAIN_AUDIO= Path("data/train/train/audios")
TEST_CSV   = Path("data/train/test/corpus_ironia_iberlef2026_test.csv")
TEST_AUDIO = Path("data/train/test/audios")
OUT_DIR    = Path("outputs"); OUT_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────
# 2. CARGA DE DATOS
# ─────────────────────────────────────────────
train_df = pd.read_csv(TRAIN_CSV)
test_df  = pd.read_csv(TEST_CSV)

print("Train shape:", train_df.shape)
print("Test  shape:", test_df.shape)
print("\nPrimeras filas train:")
print(train_df.head())
print("\nDistribución de clases:")
print(train_df["label"].value_counts())


# ─────────────────────────────────────────────
# 3. EDA — TEXTO
# ─────────────────────────────────────────────
def eda_texto(df: pd.DataFrame, split: str = "train"):
    print(f"\n{'='*50}")
    print(f"  EDA TEXTO — {split}")
    print(f"{'='*50}")

    df = df.copy()
    df["n_chars"]  = df["transcripcion"].str.len()
    df["n_words"]  = df["transcripcion"].str.split().str.len()
    df["n_punct"]  = df["transcripcion"].str.count(r'[¡!¿?…]')
    df["has_caps"] = df["transcripcion"].str.contains(r'[A-ZÁÉÍÓÚÑÜ]{2,}')

    print(df[["n_chars","n_words","n_punct"]].describe().round(1))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"EDA Texto — {split}", fontsize=14)

    # Distribución de clases
    if "label" in df.columns:
        counts = df["label"].value_counts()
        axes[0].bar(counts.index, counts.values, color=["steelblue","tomato"])
        axes[0].set_title("Distribución de clases")
        axes[0].set_ylabel("Frecuencia")
        for i, v in enumerate(counts.values):
            axes[0].text(i, v + 1, str(v), ha='center', fontweight='bold')

        # Longitud por clase
        for label, grp in df.groupby("label"):
            axes[1].hist(grp["n_words"], bins=30, alpha=0.6, label=label)
        axes[1].set_title("Nº palabras por clase")
        axes[1].set_xlabel("Palabras"); axes[1].legend()
    else:
        axes[0].axis("off")
        axes[1].hist(df["n_words"], bins=30, color="steelblue")
        axes[1].set_title("Nº palabras (test)")

    # Puntuación expresiva
    axes[2].hist(df["n_punct"], bins=20, color="mediumseagreen")
    axes[2].set_title("Puntuación expresiva (!¡?¿…)")
    axes[2].set_xlabel("Cantidad")

    plt.tight_layout()
    plt.savefig(OUT_DIR / f"eda_texto_{split}.png", dpi=150)
    plt.show()
    print(f"  → Guardado: eda_texto_{split}.png")

eda_texto(train_df, "train")
eda_texto(test_df,  "test")


# ─────────────────────────────────────────────
# 4. EDA — AUDIO  (requiere librosa)
# ─────────────────────────────────────────────
def eda_audio(df: pd.DataFrame, audio_dir: Path, split: str = "train",
              sample_n: int = 200):
    """
    Extrae estadísticas básicas de los audios:
      - Duración (segundos)
      - Energía RMS media
      - Pitch (F0) mediano
    Analiza una muestra para no tardar demasiado.
    """
    try:
        import librosa
    except ImportError:
        print("  ⚠  librosa no instalado: pip install librosa soundfile")
        return None

    print(f"\n{'='*50}")
    print(f"  EDA AUDIO — {split}  (muestra={sample_n})")
    print(f"{'='*50}")

    subset = df.sample(min(sample_n, len(df)), random_state=SEED)
    records = []
    for _, row in subset.iterrows():
        fpath = audio_dir / f"{row['id']}.flac"
        if not fpath.exists():
            continue
        try:
            y, sr = librosa.load(fpath, sr=None, mono=True)
            dur   = librosa.get_duration(y=y, sr=sr)
            rms   = float(np.sqrt(np.mean(y**2)))
            # Pitch con pyin (más robusto)
            f0, voiced_flag, _ = librosa.pyin(
                y, fmin=librosa.note_to_hz('C2'),
                fmax=librosa.note_to_hz('C7'))
            pitch_med = float(np.nanmedian(f0)) if voiced_flag.any() else np.nan
            rec = {"id": row["id"], "duracion_s": dur,
                   "rms": rms, "pitch_med_hz": pitch_med}
            if "label" in row: rec["label"] = row["label"]
            records.append(rec)
        except Exception as e:
            print(f"    Error {row['id']}: {e}")

    if not records:
        print("  ⚠  No se procesó ningún audio.")
        return None

    audio_df = pd.DataFrame(records)
    print(audio_df[["duracion_s","rms","pitch_med_hz"]].describe().round(3))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"EDA Audio — {split}", fontsize=14)

    axes[0].hist(audio_df["duracion_s"], bins=30, color="cornflowerblue")
    axes[0].set_title("Duración (s)"); axes[0].set_xlabel("segundos")

    axes[1].hist(audio_df["rms"].dropna(), bins=30, color="darkorange")
    axes[1].set_title("Energía RMS"); axes[1].set_xlabel("RMS")

    if "label" in audio_df.columns:
        for label, grp in audio_df.groupby("label"):
            axes[2].hist(grp["pitch_med_hz"].dropna(), bins=20,
                         alpha=0.6, label=label)
        axes[2].legend()
    else:
        axes[2].hist(audio_df["pitch_med_hz"].dropna(), bins=20,
                     color="mediumpurple")
    axes[2].set_title("Pitch mediano (Hz)"); axes[2].set_xlabel("Hz")

    plt.tight_layout()
    plt.savefig(OUT_DIR / f"eda_audio_{split}.png", dpi=150)
    plt.show()
    print(f"  → Guardado: eda_audio_{split}.png")
    return audio_df

# audio_stats_train = eda_audio(train_df, TRAIN_AUDIO, "train")


# ─────────────────────────────────────────────
# 5. PREPROCESADO TEXTO
# ─────────────────────────────────────────────
import re

def preprocess_text(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r'\s+', ' ', text)
    # Conservar puntuación expresiva porque es señal de ironía
    return text

train_df["texto_clean"] = train_df["transcripcion"].apply(preprocess_text)
test_df["texto_clean"]  = test_df["transcripcion"].apply(preprocess_text)

# Encodear etiquetas
LABEL2ID = {"ironia": 1, "no_ironia": 0}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
train_df["label_id"] = train_df["label"].map(LABEL2ID)


# ─────────────────────────────────────────────
# 6. SPLIT TRAIN / VAL  (stratified)
# ─────────────────────────────────────────────
from sklearn.model_selection import train_test_split

X_tr, X_val, y_tr, y_val = train_test_split(
    train_df["texto_clean"].values,
    train_df["label_id"].values,
    test_size=0.15,
    stratify=train_df["label_id"].values,
    random_state=SEED
)
print(f"\nTrain: {len(X_tr)}  |  Val: {len(X_val)}")
print("Distribución val:", Counter(y_val))


# ─────────────────────────────────────────────
# 7. FUNCIÓN DE EVALUACIÓN
# ─────────────────────────────────────────────
from sklearn.metrics import (classification_report, f1_score,
                              confusion_matrix, ConfusionMatrixDisplay)

def evaluate(y_true, y_pred, model_name: str = "modelo"):
    f1_macro = f1_score(y_true, y_pred, average="macro")
    print(f"\n{'─'*45}")
    print(f"  {model_name}  — F1-macro (val): {f1_macro:.4f}")
    print(f"{'─'*45}")
    print(classification_report(
        y_true, y_pred,
        target_names=["no_ironia", "ironia"]
    ))

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["no_ironia", "ironia"]
    )
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Matriz de confusión — {model_name}\nF1-macro={f1_macro:.4f}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"cm_{model_name.replace(' ','_')}.png", dpi=150)
    plt.show()
    return f1_macro


# ─────────────────────────────────────────────
# 8. TAREA 1: MODELO SOLO TEXTO
#    Opción A — Baseline rápido (TF-IDF + LogReg)
#    Opción B — Transformer (recomendado)
# ─────────────────────────────────────────────

# ── 8A. BASELINE: TF-IDF + Regresión Logística ──────────────────────────────
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

baseline_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 3),
        max_features=50_000,
        sublinear_tf=True,
        analyzer="char_wb",   # subpalabras — bueno para ironía
        min_df=2
    )),
    ("clf", LogisticRegression(
        C=1.0, max_iter=1000,
        class_weight="balanced",
        random_state=SEED
    ))
])

baseline_pipe.fit(X_tr, y_tr)
y_pred_base = baseline_pipe.predict(X_val)
f1_base = evaluate(y_pred_base, y_val, "Baseline TF-IDF+LR")


# ── 8B. TRANSFORMER: beto / roberta-base-bne ────────────────────────────────
def train_transformer_text(
    X_tr, y_tr, X_val, y_val,
    model_name: str = "dccuchile/bert-base-spanish-wwm-cased",
    # Alternativas recomendadas:
    #   "PlanTL-GOB-ES/roberta-base-bne"   ← muy bueno para español
    #   "dccuchile/bert-base-spanish-wwm-cased"
    #   "pysentimiento/robertuito-base-uncased" ← entrenado en Twitter/ironía
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 2e-5,
    max_len: int = 128,
):
    """
    Fine-tuning de un transformer para clasificación binaria.
    Devuelve el modelo entrenado y las predicciones en validación.
    """
    try:
        import torch
        from torch.utils.data import Dataset, DataLoader
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
        from torch.optim import AdamW

    except ImportError:
        print("  ⚠  torch/transformers no instalados. Saltando transformer.")
        return None, None

    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'

    print(f"\n  Entrenando transformer en {device}  ({model_name})")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    ).to(device)

    class IroniaDataset(Dataset):
        def __init__(self, texts, labels=None):
            self.enc = tokenizer(
                list(texts), truncation=True,
                padding="max_length", max_length=max_len,
                return_tensors="pt"
            )
            self.labels = labels

        def __len__(self): return self.enc["input_ids"].shape[0]

        def __getitem__(self, idx):
            item = {k: v[idx] for k, v in self.enc.items()}
            if self.labels is not None:
                item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item

    train_ds = IroniaDataset(X_tr, y_tr)
    val_ds   = IroniaDataset(X_val, y_val)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_dl) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )

    best_f1, best_preds = 0, None
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in train_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
            total_loss += loss.item()

        # Validación
        model.eval()
        preds_all = []
        with torch.no_grad():
            for batch in val_dl:
                batch = {k: v.to(device) for k, v in batch.items()}
                logits = model(**batch).logits
                preds_all.extend(logits.argmax(-1).cpu().numpy())

        f1_ep = f1_score(y_val, preds_all, average="macro")
        print(f"  Epoch {epoch+1}/{epochs}  loss={total_loss/len(train_dl):.4f}"
              f"  F1-macro-val={f1_ep:.4f}")

        if f1_ep > best_f1:
            best_f1 = f1_ep
            best_preds = preds_all
            model.save_pretrained(OUT_DIR / "best_text_model")
            tokenizer.save_pretrained(OUT_DIR / "best_text_model")

    print(f"\n  Mejor F1-macro en val: {best_f1:.4f}")
    return model, best_preds


text_model, y_pred_transformer = train_transformer_text(X_tr, y_tr, X_val, y_val)

if y_pred_transformer is not None:
    f1_trans = evaluate(y_pred_transformer, y_val, "Transformer Texto")


# ─────────────────────────────────────────────
# 9. TAREA 2: MODELO TEXTO + AUDIO
#    Estrategia: fusión tardía (late fusion)
#    → Extrae embeddings de audio con Wav2Vec2
#    → Combina con embeddings de texto
#    → Cabeza de clasificación conjunta
# ─────────────────────────────────────────────

def extract_audio_features(ids, audio_dir: Path,
                           model_name: str = "facebook/wav2vec2-base",
                           cache_file: Path = None):

    try:
        import torch, torchaudio
        import numpy as np
        from tqdm import tqdm
        from transformers import Wav2Vec2Processor, Wav2Vec2Model
    except ImportError:
        print("⚠ Falta instalar torchaudio / transformers / tqdm")
        return None

    # ── Cache ─────────────────────────────
    if cache_file is not None and cache_file.exists():
        print(f"✓ Cargando embeddings desde cache: {cache_file}")
        return np.load(cache_file)

    # ── Device ────────────────────────────
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"Usando device: {device}")

    processor = Wav2Vec2Processor.from_pretrained(model_name)
    audio_model = Wav2Vec2Model.from_pretrained(model_name).to(device)
    audio_model.eval()

    TARGET_SR = 16_000
    feats = []

    # ── Progreso ──────────────────────────
    for uid in tqdm(ids, desc="Extrayendo audio embeddings"):

        fpath = audio_dir / f"{uid}.flac"

        if not fpath.exists():
            feats.append(np.zeros(audio_model.config.hidden_size))
            continue

        waveform, sr = torchaudio.load(fpath)

        if sr != TARGET_SR:
            waveform = torchaudio.functional.resample(
                waveform, sr, TARGET_SR
            )

        waveform = waveform.mean(0).numpy()

        inputs = processor(
            waveform,
            sampling_rate=TARGET_SR,
            return_tensors="pt",
            padding=True
        )

        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.inference_mode():
            hidden = audio_model(**inputs).last_hidden_state

        emb = hidden.mean(1).squeeze().cpu().numpy()
        feats.append(emb)

    feats = np.stack(feats)

    # ── Guardar cache ─────────────────────
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, feats)
        print(f"✓ Embeddings guardados en {cache_file}")

    return feats


def train_multimodal(train_df, val_df_idx, audio_dir: Path):
    """
    Fusión tardía simple:
      1. Embeddings de texto  (TF-IDF → SVD → 256 dims) O transformer
      2. Embeddings de audio  (Wav2Vec2 → mean pooling)
      3. Concatenación → MLP → clasificación
    Para fusión temprana o attention fusion, ver comentarios al final.
    """
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import StandardScaler
    from sklearn.neural_network import MLPClassifier

    # Índices de val dentro de train_df
    val_mask  = train_df.index.isin(val_df_idx)
    tr_mask   = ~val_mask

    texts_tr  = train_df.loc[tr_mask,  "texto_clean"].values
    texts_val = train_df.loc[val_mask,  "texto_clean"].values
    ids_tr    = train_df.loc[tr_mask,  "id"].values
    ids_val   = train_df.loc[val_mask,  "id"].values
    y_tr_mm   = train_df.loc[tr_mask,  "label_id"].values
    y_val_mm  = train_df.loc[val_mask,  "label_id"].values

    # ── Texto ──────────────────────────────────
    tfidf = TfidfVectorizer(ngram_range=(1,2), max_features=30_000,
                             sublinear_tf=True, min_df=2)
    svd   = TruncatedSVD(n_components=256, random_state=SEED)
    scaler_txt = StandardScaler()

    X_txt_tr  = scaler_txt.fit_transform(
        svd.fit_transform(tfidf.fit_transform(texts_tr)))
    X_txt_val = scaler_txt.transform(
        svd.transform(tfidf.transform(texts_val)))

    # ── Audio ──────────────────────────────────
    print("\n  Extrayendo features de audio (train)...")
    X_aud_tr = extract_audio_features(
        ids_tr,
        audio_dir,
        cache_file=Path("data/features/audio_train.npy")
    )
    print("  Extrayendo features de audio (val)...")
    X_aud_val = extract_audio_features(
        ids_val,
        audio_dir,
        cache_file=Path("data/features/audio_val.npy")
    )

    if X_aud_tr is None:
        print("  ⚠  Sin audio features, usando solo texto.")
        X_tr_mm, X_val_mm = X_txt_tr, X_txt_val
    else:
        scaler_aud = StandardScaler()
        X_aud_tr  = scaler_aud.fit_transform(X_aud_tr)
        X_aud_val = scaler_aud.transform(X_aud_val)
        # Late fusion: concatenación
        X_tr_mm  = np.concatenate([X_txt_tr,  X_aud_tr],  axis=1)
        X_val_mm = np.concatenate([X_txt_val, X_aud_val], axis=1)

    # ── MLP ────────────────────────────────────
    mlp = MLPClassifier(
        hidden_layer_sizes=(512, 128),
        activation="relu",
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=SEED,
        learning_rate_init=1e-3,
    )
    mlp.fit(X_tr_mm, y_tr_mm)
    y_pred_mm = mlp.predict(X_val_mm)
    f1_mm = evaluate(y_pred_mm, y_val_mm, "Multimodal (texto+audio)")
    return mlp, f1_mm


# Crear índices val (reutilizamos el split de antes)
val_indices = train_df.iloc[
    train_test_split(range(len(train_df)),
                     test_size=0.15, stratify=train_df["label_id"],
                     random_state=SEED)[1]
].index

# Descomentar cuando audio esté disponible:
mm_model, f1_mm = train_multimodal(train_df, val_indices, TRAIN_AUDIO)


# ─────────────────────────────────────────────
# 10. PREDICCIÓN SOBRE TEST → CSV
# ─────────────────────────────────────────────

def predict_and_save(model, test_texts, test_ids,
                     filename: str = "predicciones.csv",
                     use_transformer: bool = False,
                     tokenizer=None, device="cpu",
                     max_len: int = 128, batch_size: int = 32):
    """
    Genera el CSV de entrega con columnas: id, label
    """
    if use_transformer:
        import torch
        from torch.utils.data import DataLoader
        from transformers import AutoTokenizer

        enc = tokenizer(
            list(test_texts), truncation=True, padding="max_length",
            max_length=max_len, return_tensors="pt"
        )
        from torch.utils.data import TensorDataset
        ds = TensorDataset(*[enc[k] for k in enc])
        dl = DataLoader(ds, batch_size=batch_size)
        model.eval()
        preds = []
        with torch.no_grad():
            for batch in dl:
                batch = {k: b.to(device)
                         for k, b in zip(enc.keys(), batch)}
                logits = model(**batch).logits
                preds.extend(logits.argmax(-1).cpu().numpy())
    else:
        preds = model.predict(test_texts)

    labels = [ID2LABEL[p] for p in preds]
    out_df = pd.DataFrame({"id": test_ids, "label": labels})
    out_path = OUT_DIR / filename
    out_df.to_csv(out_path, index=False)
    print(f"\n  ✓ Predicciones guardadas en {out_path}")
    print(out_df["label"].value_counts())
    return out_df


# ── Usando el baseline (siempre disponible) ──
pred_df = predict_and_save(
    baseline_pipe,
    test_df["texto_clean"].values,
    test_df["id"].values,
    filename="predicciones_baseline.csv"
)

# ── Usando transformer (si se entrenó) ──────
if text_model is not None:
    import torch
    from transformers import AutoTokenizer
    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    tok = AutoTokenizer.from_pretrained(OUT_DIR / "best_text_model")
    predict_and_save(
        text_model, test_df["texto_clean"].values, test_df["id"].values,
        filename="predicciones_transformer.csv",
        use_transformer=True, tokenizer=tok, device=device
    )


# ─────────────────────────────────────────────
# 11. RESUMEN FINAL
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("  RESUMEN DE MODELOS")
print("="*55)
print(f"  Baseline TF-IDF+LR   F1-macro val: {f1_base:.4f}")
if 'y_pred_transformer' in dir() and y_pred_transformer is not None:
    print(f"  Transformer texto    F1-macro val: {f1_trans:.4f}")
print("="*55)
print("\n  Ficheros generados en outputs/:")
for f in sorted(OUT_DIR.iterdir()):
    print(f"    {f.name}")
