"""
02_search_t2.py — Systematic grid search over FusionNet T2

Tests hyperparameter and architecture combinations on a fixed T1 encoder,
without retraining the text or audio encoders on each run.

Axes explored:
  - txt_mode     : how to extract text representations from the T1 encoder
                   'cls'   — [CLS] token (tends to overfit to the split)
                   'mean'  — mean over all tokens
                   'mean4' — mean of the last 4 hidden layers
                   'sbert' — split-agnostic SBERT (control)
  - hidden_dim   : FusionNet capacity (128, 192, 256)
  - dropout      : (p_block1, p_block2)
  - lr           : FusionNet learning rate
  - batch_size   : also acts as a regularizer
  - weight_decay : AdamW regularization
  - label_smooth : label smoothing on the FusionNet loss

Usage:
  # Full grid on attempt 3-1
  python 06_search_t2.py --t1-attempt 3-1

  # Quick txt_mode diagnostic (~4 runs)
  python 06_search_t2.py --t1-attempt 3-1 --mode txt_mode

  # Custom grid with run limit
  python 06_search_t2.py --t1-attempt 3-1 --mode full --max-runs 20

  # Print summary of an already-completed grid
  python 06_search_t2.py --t1-attempt 3-1 --summary-only
"""

import argparse
import json
import os
import pickle
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from config import CACHE_DIR, SEED, TEST_AUDIO, TRAIN_AUDIO, evaluate, id_to_submit, load_data


# ──────────────────────────────────────────────────────────────────────────────
# TEXT ENCODERS — multiple pooling strategies
# ──────────────────────────────────────────────────────────────────────────────

def encode_text_cls(texts, model_dir, device, cache_file=None,
                    recalcular=False, max_len=128, batch_size=64):
    """[CLS] token from the fine-tuned T1 encoder."""
    if not recalcular and cache_file and cache_file.exists():
        arr = np.load(cache_file)
        print(f"    Loaded cls cache {cache_file.name}  {arr.shape}")
        return arr
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    rob = AutoModel.from_pretrained(model_dir).to(device); rob.eval()
    for p in rob.parameters(): p.requires_grad_(False)
    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(list(texts[i:i+batch_size]), truncation=True, max_length=max_len,
                      padding=True, return_tensors="pt").to(device)
            embs.append(rob(**enc).last_hidden_state[:, 0, :].cpu().float().numpy())
    result = np.concatenate(embs)
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, result)
    return result


def encode_text_mean(texts, model_dir, device, cache_file=None,
                     recalcular=False, max_len=128, batch_size=64):
    """Mean over all tokens, excluding padding."""
    if not recalcular and cache_file and cache_file.exists():
        arr = np.load(cache_file)
        print(f"    Loaded mean cache {cache_file.name}  {arr.shape}")
        return arr
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    rob = AutoModel.from_pretrained(model_dir).to(device); rob.eval()
    for p in rob.parameters(): p.requires_grad_(False)
    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(list(texts[i:i+batch_size]), truncation=True, max_length=max_len,
                      padding=True, return_tensors="pt").to(device)
            out  = rob(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            mean = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)
            embs.append(mean.cpu().float().numpy())
    result = np.concatenate(embs)
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, result)
    return result


def encode_text_mean4(texts, model_dir, device, cache_file=None,
                      recalcular=False, max_len=128, batch_size=32):
    """Mean over the last 4 hidden layers — less biased toward the fine-tuning objective."""
    if not recalcular and cache_file and cache_file.exists():
        arr = np.load(cache_file)
        print(f"    Loaded mean4 cache {cache_file.name}  {arr.shape}")
        return arr
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    rob = AutoModel.from_pretrained(model_dir, output_hidden_states=True).to(device)
    rob.eval()
    for p in rob.parameters(): p.requires_grad_(False)
    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc  = tok(list(texts[i:i+batch_size]), truncation=True, max_length=max_len,
                       padding=True, return_tensors="pt").to(device)
            out  = rob(**enc)
            # Stack last 4 layers: (4, B, seq, 768) → mean over layers and tokens
            last4 = torch.stack(out.hidden_states[-4:], dim=0)
            mask  = enc["attention_mask"].unsqueeze(0).unsqueeze(-1).float()
            mean  = (last4 * mask).sum(2) / mask.sum(2).clamp(min=1)  # (4, B, 768)
            embs.append(mean.mean(0).cpu().float().numpy())            # (B, 768)
    result = np.concatenate(embs)
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, result)
    return result


def encode_text_sbert(texts, device, cache_file=None, recalcular=False,
                       model_name="paraphrase-multilingual-mpnet-base-v2"):
    """
    Split-agnostic encoder.
    Falls back to AutoModel mean pooling for local paths or non-ST models.
    """
    if not recalcular and cache_file and cache_file.exists():
        arr = np.load(cache_file)
        print(f"    Loaded sbert cache {cache_file.name}  {arr.shape}")
        return arr

    import os as _os
    is_local = _os.path.isdir(model_name)

    if not is_local:
        try:
            from sentence_transformers import SentenceTransformer
            print(f"    Encoding with SentenceTransformer [{model_name}]...")
            sbert  = SentenceTransformer(model_name, device=device)
            result = sbert.encode(list(texts), batch_size=128, show_progress_bar=False,
                                  convert_to_numpy=True, normalize_embeddings=True)
            if cache_file:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_file, result)
            return result
        except Exception as e:
            print(f"    SentenceTransformer failed ({e}) — falling back to AutoModel mean pooling")

    # AutoModel mean pooling for local models or fallback
    import torch
    from transformers import AutoModel, AutoTokenizer
    label = _os.path.basename(model_name) if is_local else model_name
    print(f"    Encoding with AutoModel mean pooling [{label}]...")
    tok = AutoTokenizer.from_pretrained(model_name)
    mod = AutoModel.from_pretrained(model_name).to(device)
    mod.eval()
    for p in mod.parameters(): p.requires_grad_(False)
    embs, tl = [], list(texts)
    with torch.no_grad():
        for i in range(0, len(tl), 64):
            enc  = tok(tl[i:i+64], truncation=True, max_length=128,
                       padding=True, return_tensors="pt").to(device)
            out  = mod(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            mean = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)
            embs.append(mean.cpu().float().numpy())
    result = np.concatenate(embs)
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, result)
    return result


def get_text_embeddings(mode, tr, val, test_df, t1_dir, device,
                        cache_dir, recalcular=False, max_len=128,
                        txt_model="paraphrase-multilingual-mpnet-base-v2"):
    """Dispatcher: returns (X_txt_tr, X_txt_val, X_txt_test) for the given mode."""
    model_slug = txt_model.replace("/","_").replace("-","_")[:25]
    cf_mode    = mode if mode != "sbert" else f"sbert_{model_slug}"
    cf = lambda sp: cache_dir / f"txt_{cf_mode}_{sp}.npy"

    if mode == "cls":
        fn = encode_text_cls
        return (fn(tr["texto_clean"].values,      t1_dir, device, cf("train"), recalcular, max_len),
                fn(val["texto_clean"].values,     t1_dir, device, cf("val"),   recalcular, max_len),
                fn(test_df["texto_clean"].values, t1_dir, device, cf("test"),  recalcular, max_len))

    elif mode == "mean":
        fn = encode_text_mean
        return (fn(tr["texto_clean"].values,      t1_dir, device, cf("train"), recalcular, max_len),
                fn(val["texto_clean"].values,     t1_dir, device, cf("val"),   recalcular, max_len),
                fn(test_df["texto_clean"].values, t1_dir, device, cf("test"),  recalcular, max_len))

    elif mode == "mean4":
        fn = encode_text_mean4
        return (fn(tr["texto_clean"].values,      t1_dir, device, cf("train"), recalcular, max_len),
                fn(val["texto_clean"].values,     t1_dir, device, cf("val"),   recalcular, max_len),
                fn(test_df["texto_clean"].values, t1_dir, device, cf("test"),  recalcular, max_len))

    elif mode == "sbert":
        fn = encode_text_sbert
        return (fn(tr["texto_clean"].values,      device, cf("train"), recalcular, txt_model),
                fn(val["texto_clean"].values,     device, cf("val"),   recalcular, txt_model),
                fn(test_df["texto_clean"].values, device, cf("test"),  recalcular, txt_model))

    else:
        raise ValueError(f"Unknown txt_mode: {mode}")


# ──────────────────────────────────────────────────────────────────────────────
# AUDIO AND ACOUSTIC LOADING (mirrors 05_train_joint)
# ──────────────────────────────────────────────────────────────────────────────

ACOUSTIC_FEATURES = [
    "pitch_std","pitch_slope_end","pitch_mean","pitch_median","pitch_range","voiced_ratio",
    "duracion_s","rms","zcr","silence_ratio",
    "spectral_centroid","spectral_rolloff","spectral_bandwidth","spectral_flatness",
    "mfcc_1","mfcc_2","mfcc_3","mfcc_4","mfcc_5","mfcc_6","mfcc_7","mfcc_8",
    "mfcc_9","mfcc_10","mfcc_11","mfcc_12","mfcc_13",
    "mfcc_1_std","mfcc_2_std","mfcc_3_std","mfcc_4_std","mfcc_5_std","mfcc_6_std",
    "mfcc_7_std","mfcc_8_std","mfcc_9_std","mfcc_10_std","mfcc_11_std","mfcc_12_std","mfcc_13_std",
    "delta_mfcc_1","delta_mfcc_2","delta_mfcc_3","delta_mfcc_4","delta_mfcc_5","delta_mfcc_6",
    "delta_mfcc_7","delta_mfcc_8","delta_mfcc_9","delta_mfcc_10","delta_mfcc_11",
    "delta_mfcc_12","delta_mfcc_13",
    "tempo_bpm","onset_strength_mean","onset_strength_std",
]


def load_acoustic(ids, parquet_path, label=""):
    if not parquet_path.exists():
        return np.zeros((len(ids), len(ACOUSTIC_FEATURES)), dtype=np.float32)
    df = pd.read_parquet(parquet_path)
    df["id"] = df["id"].astype(str)
    av  = [c for c in ACOUSTIC_FEATURES if c in df.columns]
    res = df.set_index("id")[av].reindex([str(i) for i in ids]).fillna(0.).values.astype(np.float32)
    mis = len(ACOUSTIC_FEATURES) - len(av)
    if mis:
        res = np.concatenate([res, np.zeros((len(ids), mis), dtype=np.float32)], axis=1)
    return res


def normalize_features(X_txt_tr, X_txt_val, X_txt_test,
                        X_aud_tr, X_aud_val, X_aud_test,
                        X_ac_tr,  X_ac_val,  X_ac_test):
    from sklearn.preprocessing import RobustScaler, StandardScaler

    # Audio: global StandardScaler
    sc_a = StandardScaler()
    sc_a.fit(np.concatenate([X_aud_tr, X_aud_val, X_aud_test]))
    X_aud_tr  = sc_a.transform(X_aud_tr)
    X_aud_val = sc_a.transform(X_aud_val)
    X_aud_test= sc_a.transform(X_aud_test)

    # Acoustics: RobustScaler to handle outliers
    sc_ac = RobustScaler(quantile_range=(5., 95.))
    sc_ac.fit(np.concatenate([X_ac_tr, X_ac_val, X_ac_test]))
    X_ac_tr  = sc_ac.transform(X_ac_tr)
    X_ac_val = sc_ac.transform(X_ac_val)
    X_ac_test= sc_ac.transform(X_ac_test)

    X_tr  = np.concatenate([X_txt_tr,  X_aud_tr,  X_ac_tr],  axis=1).astype(np.float32)
    X_val = np.concatenate([X_txt_val, X_aud_val, X_ac_val], axis=1).astype(np.float32)
    X_te  = np.concatenate([X_txt_test,X_aud_test,X_ac_test],axis=1).astype(np.float32)
    return X_tr, X_val, X_te


# ──────────────────────────────────────────────────────────────────────────────
# FUSIONNET — configurable parameters
# ──────────────────────────────────────────────────────────────────────────────

def build_and_train_fusionnet(X_tr, y_tr, X_val, y_val,
                               dim_txt, dim_aud, dim_acust,
                               device,
                               hidden_dim=256,
                               txt_proj_dim=128,
                               aud_proj_dim=256,
                               acust_proj_dim=128,
                               dropout1=0.50, dropout2=0.45,
                               txt_dropout=0.0,
                               lr=1e-4, weight_decay=0.05,
                               batch_size=64, epochs=60,
                               patience=7, label_smooth=0.0,
                               dup_ids_tr=None):
    """
    Build and train FusionNet with the given hyperparameters.
    Returns (model, history, best_f1).

    txt_proj_dim  : text projection dimension. Smaller values (32-64) force the
                    model to rely less on text alone.
    aud_proj_dim  : audio projection dimension. Increasing to 512 compensates
                    when txt_proj_dim is reduced.
    txt_dropout   : dropout applied to text input before projection. Values of
                    0.3-0.5 randomly mask part of the text signal per batch,
                    encouraging the audio stream to learn complementary features.
    """
    import torch, torch.nn as nn
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from torch.utils.data import DataLoader, TensorDataset
    from tqdm import tqdm

    hd  = hidden_dim
    tpd = txt_proj_dim
    apd = aud_proj_dim
    cpd = acust_proj_dim

    class _Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.txt_drop  = nn.Dropout(txt_dropout) if txt_dropout > 0 else nn.Identity()
            self.txt_proj  = nn.Sequential(nn.Linear(dim_txt, tpd), nn.GELU())
            self.aud_proj  = nn.Sequential(nn.Linear(dim_aud, apd), nn.GELU())
            fi = tpd + apd
            if dim_acust > 0:
                self.acust_proj = nn.Sequential(nn.Linear(dim_acust, cpd), nn.GELU())
                fi += cpd
            else:
                self.acust_proj = None
            self.block1 = nn.Sequential(nn.Linear(fi, hd), nn.BatchNorm1d(hd),
                                         nn.GELU(), nn.Dropout(dropout1))
            self.skip   = nn.Linear(fi, hd)
            self.block2 = nn.Sequential(nn.Linear(hd, hd//2), nn.BatchNorm1d(hd//2),
                                         nn.GELU(), nn.Dropout(dropout2))
            self.out    = nn.Linear(hd//2, 2)

        def forward(self, xt, xa, xac=None):
            parts = [self.txt_proj(self.txt_drop(xt)), self.aud_proj(xa)]
            if self.acust_proj is not None and xac is not None:
                parts.append(self.acust_proj(xac))
            f = torch.cat(parts, dim=-1)
            return self.out(self.block2(self.block1(f) + self.skip(f)))

    model = _Net().to(device)

    # Class weights
    yl = y_tr.tolist()
    nt, n0, n1 = len(yl), max(yl.count(0),1), max(yl.count(1),1)
    w0, w1 = nt/(2*n0), nt/(2*n1)

    # Sample weights for duplicates
    sw = np.ones(len(y_tr), dtype=np.float32)
    if dup_ids_tr:
        sw[list(dup_ids_tr)] = 2.0

    Xtr_t = torch.tensor(X_tr,  dtype=torch.float32)
    ytr_t = torch.tensor(y_tr,  dtype=torch.long)
    sw_t  = torch.tensor(sw,    dtype=torch.float32)
    Xv_t  = torch.tensor(X_val, dtype=torch.float32).to(device)

    nw     = min(4, os.cpu_count() or 1) if device != "cpu" else 0
    loader = DataLoader(TensorDataset(Xtr_t, ytr_t, sw_t),
                        batch_size=batch_size, shuffle=True,
                        num_workers=nw, pin_memory=(device=="cuda"))

    crit = nn.CrossEntropyLoss(
        weight=torch.tensor([w0,w1], dtype=torch.float32, device=device),
        label_smoothing=label_smooth, reduction="none")
    opt  = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch  = CosineAnnealingLR(opt, T_max=epochs, eta_min=lr*0.01)

    best_f1, best_state, no_imp = 0.0, None, 0
    history = []

    def _fwd(Xb):
        xt = Xb[:, :dim_txt]
        xa = Xb[:, dim_txt:dim_txt+dim_aud]
        xac= Xb[:, dim_txt+dim_aud:] if dim_acust > 0 else None
        return model(xt, xa, xac)

    for ep in range(1, epochs+1):
        model.train()
        tot = 0.0
        for Xb, yb, swb in loader:
            Xb, yb, swb = Xb.to(device), yb.to(device), swb.to(device)
            opt.zero_grad()
            loss = (crit(_fwd(Xb), yb) * swb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        sch.step()

        model.eval()
        with torch.inference_mode():
            lv = _fwd(Xv_t)
        f1v = float(f1_score(y_val, lv.argmax(-1).cpu().numpy(), average="macro"))
        avl = tot / len(loader)
        history.append({"epoch": ep, "train_loss": round(avl,4), "f1_val": round(f1v,4)})

        if f1v > best_f1:
            best_f1    = f1v
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= patience:
            break

    model.load_state_dict(best_state)
    return model, history, best_f1


def predict_proba_net(model, X, dim_txt, dim_aud, dim_acust, device):
    import torch, torch.nn.functional as F
    model.eval()
    Xt = torch.tensor(X, dtype=torch.float32).to(device)
    xt = Xt[:, :dim_txt]
    xa = Xt[:, dim_txt:dim_txt+dim_aud]
    xac= Xt[:, dim_txt+dim_aud:] if dim_acust > 0 else None
    with torch.inference_mode():
        lg = model(xt, xa, xac)
    return F.softmax(lg, dim=-1).cpu().float().numpy()


def tune_threshold(proba_val, y_val, n_steps=50):
    best_thr, best_f1 = 0.5, 0.0
    for thr in np.linspace(0.25, 0.75, n_steps):
        f1 = float(f1_score(y_val, (proba_val[:,1]>=thr).astype(int), average="macro"))
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    return best_thr, best_f1


# ──────────────────────────────────────────────────────────────────────────────
# GRID DEFINITIONS
# ──────────────────────────────────────────────────────────────────────────────

GRIDS = {
    # Quick diagnostic: only test text encoders (~4 runs)
    "txt_mode": {
        "txt_mode":      ["cls", "mean", "mean4", "sbert"],
        "txt_model":     ["paraphrase-multilingual-mpnet-base-v2"],
        "hidden_dim":    [256],
        "dropout":       [(0.50, 0.45)],
        "txt_proj_dim":  [128],
        "aud_proj_dim":  [256],
        "acust_proj_dim":[128],
        "txt_dropout":   [0.0],
        "lr":            [1e-4],
        "batch_size":    [64],
        "weight_decay":  [0.05],
        "label_smooth":  [0.0],
    },
    # Compare Spanish text models (~4 runs, ~30 min)
    "txt_model_es": {
        "txt_mode":      ["sbert"],
        "txt_model":     [
            "paraphrase-multilingual-mpnet-base-v2",
            "/Users/carlosdi/Documents/mine/HISEMOTIONS-2026-dev/models/roberta-base-bne",
            "dccuchile/bert-base-spanish-wwm-cased",
        ],
        "hidden_dim":    [256],
        "dropout":       [(0.60, 0.55)],
        "txt_proj_dim":  [128],
        "aud_proj_dim":  [256],
        "acust_proj_dim":[128],
        "txt_dropout":   [0.20],
        "lr":            [1e-4],
        "batch_size":    [64],
        "weight_decay":  [0.05],
        "label_smooth":  [0.0],
    },
    # Capacity grid (~9 runs)
    "capacity": {
        "txt_mode":      ["mean4"],
        "hidden_dim":    [128, 192, 256],
        "dropout":       [(0.50, 0.45), (0.55, 0.50), (0.60, 0.55)],
        "txt_proj_dim":  [128],
        "aud_proj_dim":  [256],
        "acust_proj_dim":[128],
        "txt_dropout":   [0.0],
        "lr":            [1e-4],
        "batch_size":    [64],
        "weight_decay":  [0.05],
        "label_smooth":  [0.0],
    },
    # Audio/text balance grid (~18 runs)
    # Hypothesis: smaller txt_proj + txt_dropout forces audio to contribute more
    "audio_balance": {
        "txt_mode":      ["mean4", "sbert"],
        "hidden_dim":    [192, 256],
        "dropout":       [(0.55, 0.50), (0.60, 0.55)],
        "txt_proj_dim":  [32, 64, 128],
        "aud_proj_dim":  [256, 512],
        "acust_proj_dim":[128],
        "txt_dropout":   [0.0, 0.40],
        "lr":            [1e-4],
        "batch_size":    [64],
        "weight_decay":  [0.05],
        "label_smooth":  [0.0],
    },
    # Regularization grid (~16 runs)
    "regularization": {
        "txt_mode":      ["mean4"],
        "hidden_dim":    [192, 256],
        "dropout":       [(0.55, 0.50), (0.60, 0.55)],
        "txt_proj_dim":  [64, 128],
        "aud_proj_dim":  [256, 512],
        "acust_proj_dim":[128],
        "txt_dropout":   [0.0, 0.30],
        "lr":            [8e-5, 1e-4],
        "batch_size":    [64],
        "weight_decay":  [0.05, 0.10],
        "label_smooth":  [0.0, 0.05],
    },
    # LR and batch size grid (~8 runs)
    "lr_batch": {
        "txt_mode":      ["mean4"],
        "hidden_dim":    [192],
        "dropout":       [(0.55, 0.50)],
        "txt_proj_dim":  [64],
        "aud_proj_dim":  [256],
        "acust_proj_dim":[128],
        "txt_dropout":   [0.0],
        "lr":            [5e-5, 8e-5, 1e-4, 2e-4],
        "batch_size":    [32, 128],
        "weight_decay":  [0.05],
        "label_smooth":  [0.0],
    },
    # Full grid v2 (~60 runs — use --max-runs 25 for a subset)
    "full": {
        "txt_mode":      ["sbert"],
        "txt_model":     [
            "/Users/carlosdi/Documents/mine/HISEMOTIONS-2026-dev/models/roberta-base-bne",
        ],
        "hidden_dim":    [128, 192, 256],
        "dropout":       [(0.50, 0.45), (0.55, 0.50), (0.60, 0.55)],
        "txt_proj_dim":  [32, 64, 128],
        "aud_proj_dim":  [256, 512],
        "acust_proj_dim":[128],
        "txt_dropout":   [0.0, 0.30, 0.40],
        "lr":            [5e-5, 1e-4],
        "batch_size":    [64, 128],
        "weight_decay":  [0.05, 0.10],
        "label_smooth":  [0.0],
    },
}


def expand_grid(grid_def):
    keys  = list(grid_def.keys())
    vals  = [grid_def[k] for k in keys]
    runs  = []
    for combo in product(*vals):
        runs.append(dict(zip(keys, combo)))
    return runs


def run_search(args):
    import json

    # Load data and split
    train_df, test_df = load_data()
    split_path = Path(f"models/attempt-{args.t1_attempt}/split_ids.json")
    if not split_path.exists():
        raise FileNotFoundError(
            f"Split not found at {split_path}. "
            f"Make sure attempt {args.t1_attempt} has a split_ids.json.")
    data    = json.load(open(split_path))
    idx_tr  = [int(x) for x in data["train_idx"]]
    idx_val = [int(x) for x in data["val_idx"]]
    tr      = train_df.loc[idx_tr]
    val     = train_df.loc[idx_val]
    print(f"  Split loaded: train={len(tr)}  val={len(val)}")

    # Device
    import torch
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends,"mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"  Device: {device}")

    # Paths
    t1_dir   = Path(f"models/attempt-{args.t1_attempt}/t1/transformer_texto")
    out_dir  = Path(f"outputs/attempt-{args.t1_attempt}/search_{args.mode}")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"

    if not t1_dir.exists():
        print(f"  T1 model not found at {t1_dir}. txt_mode='cls/mean/mean4' will fall back to SBERT.")

    # Load audio cache (shared across runs)
    aud_model = "jonatasgrosman/wav2vec2-large-xlsr-53-spanish"
    aud_slug  = aud_model.replace("/","_")
    def ac(sp): return CACHE_DIR / f"aud_{aud_slug}_{sp}.npy"

    print("\n  Loading audio cache...")
    X_aud_tr   = np.load(ac("train")) if ac("train").exists() else None
    X_aud_val  = np.load(ac("val"))   if ac("val").exists()   else None
    X_aud_test = np.load(ac("test"))  if ac("test").exists()  else None
    if X_aud_tr is None:
        raise FileNotFoundError("Audio cache not found. Run 05_train_joint.py first.")
    print(f"  Audio: tr={X_aud_tr.shape} val={X_aud_val.shape} test={X_aud_test.shape}")

    # Load acoustic features
    pq_tr = CACHE_DIR/"EDA"/"audio_features_train.parquet"
    pq_te = CACHE_DIR/"EDA"/"audio_features_test.parquet"
    X_ac_tr   = load_acoustic(tr["id"].values,      pq_tr, "train")
    X_ac_val  = load_acoustic(val["id"].values,     pq_tr, "val")
    X_ac_test = load_acoustic(test_df["id"].values, pq_te, "test")
    print(f"  Acoustics: tr={X_ac_tr.shape}")

    # Identify ambiguous (duplicate) samples
    col      = "texto_clean" if "texto_clean" in tr.columns else "transcripcion"
    grp      = pd.concat([tr,val]).groupby(col)["label_id"].nunique()
    amb      = set(grp[grp>1].index)
    dup_ids  = set(pd.concat([tr,val]).loc[pd.concat([tr,val])[col].isin(amb),"id"].astype(str))
    dup_tr   = {i for i,uid in enumerate(tr["id"].astype(str)) if uid in dup_ids}

    # Expand grid
    grid_def = GRIDS[args.mode]
    all_runs = expand_grid(grid_def)
    if args.max_runs:
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(all_runs), size=min(args.max_runs, len(all_runs)), replace=False)
        all_runs = [all_runs[i] for i in sorted(idx)]

    print(f"\n  Grid '{args.mode}': {len(all_runs)} combinations\n")

    results = []
    txt_cache = {}  # {mode: (X_tr, X_val, X_test)} — avoid re-encoding

    for run_i, cfg in enumerate(all_runs):
        run_id  = f"run_{run_i:03d}"
        t_start = time.time()

        print(f"\n{'─'*66}")
        print(f"  [{run_id}]  {cfg}")
        print(f"{'─'*66}")

        # Text embeddings (cached per mode+model combination)
        mode      = cfg["txt_mode"]
        txt_model = cfg.get("txt_model", "paraphrase-multilingual-mpnet-base-v2")
        cache_key = f"{mode}_{txt_model}"
        if cache_key not in txt_cache:
            print(f"  Extracting text embeddings ({mode} / {txt_model.split('/')[-1]})...")
            txt_cache[cache_key] = get_text_embeddings(
                mode, tr, val, test_df, t1_dir, device,
                CACHE_DIR / f"search_{mode}", recalcular=args.recompute_text,
                txt_model=txt_model)
        X_txt_tr, X_txt_val, X_txt_test = txt_cache[cache_key]

        # Normalize and concatenate features
        X_tr, X_val_f, X_test = normalize_features(
            X_txt_tr, X_txt_val, X_txt_test,
            X_aud_tr, X_aud_val, X_aud_test,
            X_ac_tr,  X_ac_val,  X_ac_test,
        )
        dim_txt = X_txt_tr.shape[1]
        dim_aud = X_aud_tr.shape[1]
        dim_ac  = X_ac_tr.shape[1]

        # Train FusionNet
        dp1, dp2 = cfg["dropout"]
        try:
            model, history, best_f1_raw = build_and_train_fusionnet(
                X_tr, tr["label_id"].values,
                X_val_f, val["label_id"].values,
                dim_txt=dim_txt, dim_aud=dim_aud, dim_acust=dim_ac,
                device=device,
                hidden_dim     = cfg["hidden_dim"],
                txt_proj_dim   = cfg.get("txt_proj_dim", 128),
                aud_proj_dim   = cfg.get("aud_proj_dim", 256),
                acust_proj_dim = cfg.get("acust_proj_dim", 128),
                dropout1       = dp1,
                dropout2       = dp2,
                txt_dropout    = cfg.get("txt_dropout", 0.0),
                lr             = cfg["lr"],
                weight_decay   = cfg["weight_decay"],
                batch_size     = cfg["batch_size"],
                epochs         = args.epochs,
                patience       = args.patience,
                label_smooth   = cfg["label_smooth"],
                dup_ids_tr     = dup_tr,
            )
        except Exception as e:
            print(f"  Run {run_id} failed: {e}")
            continue

        # Threshold tuning on val set
        proba_val = predict_proba_net(model, X_val_f, dim_txt, dim_aud, dim_ac, device)
        best_thr, best_f1_thr = tune_threshold(proba_val, val["label_id"].values)

        best_ep = max(history, key=lambda h: h["f1_val"])
        elapsed = round(time.time() - t_start, 1)

        result = {
            "run_id":          run_id,
            **cfg,
            "dropout1":        dp1,
            "dropout2":        dp2,
            "f1_val_raw":      round(best_f1_raw, 4),
            "f1_val_thr":      round(best_f1_thr, 4),
            "best_thr":        round(best_thr, 4),
            "best_epoch":      best_ep["epoch"],
            "trloss_best":     best_ep["train_loss"],
            "n_epochs":        len(history),
            "elapsed_s":       elapsed,
            "history":         history,
        }
        results.append(result)

        # Append to JSONL (survives interruptions)
        with open(results_path, "a") as fh:
            fh.write(json.dumps({k:v for k,v in result.items() if k!="history"}) + "\n")

        # Save predictions from best run so far
        best_so_far = max(results, key=lambda r: r["f1_val_thr"])
        if result is best_so_far:
            proba_test = predict_proba_net(model, X_test, dim_txt, dim_aud, dim_ac, device)
            preds      = (proba_test[:,1] >= best_thr).astype(int)
            labs       = [id_to_submit(int(p)) for p in preds]
            pd.DataFrame({"id": test_df["id"].values, "label_t2": labs}).to_csv(
                out_dir/"pred_test_t2_best.csv", index=False)
            json.dump({k:v for k,v in result.items() if k!="history"},
                      open(out_dir/"best_config.json","w"), indent=2)

        print(f"  -> F1-val={best_f1_thr:.4f}  thr={best_thr:.3f}  "
              f"ep={best_ep['epoch']}  trloss={best_ep['train_loss']:.4f}  "
              f"[{elapsed}s]")

    print_summary(results, out_dir)
    return results


def print_summary(results, out_dir=None):
    if not results:
        print("  No results.")
        return

    sorted_r = sorted(results, key=lambda r: r["f1_val_thr"], reverse=True)

    print(f"\n{'═'*110}")
    print(f"  GRID SEARCH SUMMARY  ({len(results)} runs)")
    print(f"{'═'*110}")
    print(f"  {'rank':>4}  {'run':>8}  {'mode':>6}  {'hd':>4}  {'tpd':>4}  {'apd':>4}  "
          f"{'tdp':>5}  {'dp1':>5}  {'dp2':>5}  {'lr':>7}  {'bs':>4}  {'wd':>5}  "
          f"{'F1val':>7}  {'ep*':>4}  {'trl*':>6}")
    print(f"  {'─'*106}")

    for rank, r in enumerate(sorted_r[:20], 1):
        dp = r.get("dropout") or (r.get("dropout1","-"), r.get("dropout2","-"))
        if isinstance(dp, list): dp = tuple(dp)
        tpd = r.get("txt_proj_dim", 128)
        apd = r.get("aud_proj_dim", 256)
        tdp = r.get("txt_dropout",  0.0)
        print(f"  {rank:>4}  {r['run_id']:>8}  {r['txt_mode']:>6}  "
              f"{r['hidden_dim']:>4}  {tpd:>4}  {apd:>4}  "
              f"{tdp:>5.2f}  {float(dp[0]):>5.2f}  {float(dp[1]):>5.2f}  "
              f"{r['lr']:>7.0e}  {r['batch_size']:>4}  {r['weight_decay']:>5.2f}  "
              f"{r['f1_val_thr']:>7.4f}  {r['best_epoch']:>4}  {r['trloss_best']:>6.4f}")

    best = sorted_r[0]
    _dp = best.get("dropout") or (best.get("dropout1", "-"), best.get("dropout2", "-"))
    if isinstance(_dp, list): _dp = tuple(_dp)
    print(f"\n  BEST: {best['run_id']}  F1-val={best['f1_val_thr']:.4f}")
    print(f"    txt_mode={best['txt_mode']}  hidden_dim={best['hidden_dim']}  "
          f"txt_proj_dim={best.get('txt_proj_dim',128)}  aud_proj_dim={best.get('aud_proj_dim',256)}")
    print(f"    txt_dropout={best.get('txt_dropout',0.0)}  dropout=({_dp[0]}, {_dp[1]})  "
          f"wd={best['weight_decay']}  lr={best['lr']}  batch={best['batch_size']}")
    print(f"    Best epoch={best['best_epoch']}  trloss={best['trloss_best']:.4f}")

    if out_dir:
        df = pd.DataFrame([{k:v for k,v in r.items() if k!="history"} for r in sorted_r])
        df.to_csv(out_dir/"summary.csv", index=False)
        print(f"\n  Results saved to {out_dir}/")
        print(f"    summary.csv           — full table sorted by F1-val")
        print(f"    results.jsonl         — complete results (append mode)")
        print(f"    best_config.json      — best configuration")
        print(f"    pred_test_t2_best.csv — test predictions from best run")

    print(f"{'═'*90}")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="06_search_t2.py — FusionNet T2 grid search")

    parser.add_argument("--t1-attempt",    type=str, required=True,
                        help="Attempt to use as T1 source (e.g. 3-1, 13)")
    parser.add_argument("--mode",          type=str, default="txt_model_es",
                        choices=list(GRIDS.keys()),
                        help="Grid to run. 'txt_model_es' compares Spanish models. "
                             "'audio_balance' optimizes text/audio balance. 'full' runs everything.")
    parser.add_argument("--max-runs",      type=int, default=None,
                        help="Limit number of runs (random sample from the grid)")
    parser.add_argument("--epochs",        type=int, default=60)
    parser.add_argument("--patience",      type=int, default=7)
    parser.add_argument("--recompute-text", action="store_true", dest="recompute_text",
                        help="Force re-extraction of text embeddings")
    parser.add_argument("--summary-only",  action="store_true",
                        help="Only print summary of an already-completed grid")

    args = parser.parse_args()

    if args.summary_only:
        results_path = Path(f"outputs/attempt-{args.t1_attempt}/search_{args.mode}/results.jsonl")
        if not results_path.exists():
            print(f"Results file not found: {results_path}")
        else:
            results = [json.loads(l) for l in open(results_path)]
            print_summary(results)
    else:
        run_search(args)
