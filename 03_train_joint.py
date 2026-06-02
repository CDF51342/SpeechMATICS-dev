"""
03_train_joint.py — Joint training for T1 (text-only) and T2 (text+audio)

Usage:
  python 03_train_joint.py --attempt 14
  python 03_train_joint.py --attempt 14 --t2-hidden-dim 384
  python 03_train_joint.py --attempt 14 --t2-scheduler plateau
  python 03_train_joint.py --attempt 14 --only-t1
  python 03_train_joint.py --attempt 14 --only-t2 --recompute-text
"""

import argparse
import json
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from config import (
    CACHE_DIR, SEED, TEST_AUDIO, TRAIN_AUDIO,
    evaluate, id_to_submit, load_data,
)


# ──────────────────────────────────────────────────────────────────────────────
# UTILITIES
# ──────────────────────────────────────────────────────────────────────────────

def get_device_and_precision():
    import torch
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        cap  = torch.cuda.get_device_capability(0)
        print(f"  GPU  : {name}  (compute {cap[0]}.{cap[1]})")
        bf16 = cap[0] >= 8
        fp16 = not bf16
        dtype = torch.bfloat16 if bf16 else torch.float16
        print(f"  Precision : {'bf16' if bf16 else 'fp16'}")
        return "cuda", dtype, bf16, fp16
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("  Device : Apple MPS  (fp32)")
        return "mps", None, False, False
    print("  Device : CPU  (training will be slow)")
    return "cpu", None, False, False


def make_split(train_df, val_size=0.15):
    idx_tr, idx_val = train_test_split(
        train_df.index, test_size=val_size,
        stratify=train_df["label_id"], random_state=SEED,
    )
    tr, val = train_df.loc[idx_tr], train_df.loc[idx_val]
    print(f"\n  Split  →  train: {len(tr)}  |  val: {len(val)}")
    print(f"  Val class distribution: {Counter(val['label_id'])}")
    return tr, val


def load_split(train_df, split_path):
    data    = json.load(open(split_path))
    idx_tr  = [int(x) for x in data["train_idx"]]
    idx_val = [int(x) for x in data["val_idx"]]
    tr, val = train_df.loc[idx_tr], train_df.loc[idx_val]
    print(f"  Split loaded ({split_path.name}) → train: {len(tr)}  val: {len(val)}")
    return tr, val


def save_split(tr, val, path):
    json.dump({
        "train_idx": [int(x) for x in tr.index.tolist()],
        "val_idx":   [int(x) for x in val.index.tolist()],
        "train_ids": [str(x) for x in tr["id"].values],
        "val_ids":   [str(x) for x in val["id"].values],
    }, open(path, "w"), ensure_ascii=False)
    print(f"  Split saved: {path}")


def tune_threshold(proba_val, y_val, n_steps=50):
    best_thr, best_f1 = 0.5, 0.0
    for thr in np.linspace(0.30, 0.70, n_steps):
        f1 = float(f1_score(y_val, (proba_val[:, 1] >= thr).astype(int), average="macro"))
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    print(f"  Threshold tuning → thr={best_thr:.3f}  F1-macro-val={best_f1:.4f}")
    return best_thr


def _softmax(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _fstats(name, X):
    print(f"    {name:28s}  mean={X.mean():.4f}  std={X.std():.4f}  "
          f"min={X.min():.4f}  max={X.max():.4f}  shape={X.shape}")


# ──────────────────────────────────────────────────────────────────────────────
# T1 — TEXT TRANSFORMER
# ──────────────────────────────────────────────────────────────────────────────

class WeightedTrainer:
    """HuggingFace Trainer with class weights, label smoothing, and layer-wise LR."""

    @staticmethod
    def make(class_weights_tensor, label_smoothing=0.0,
             encoder_params=None, head_params=None,
             encoder_lr=5e-6, head_lr=1e-4, weight_decay=0.05, **kwargs):
        import torch.nn as nn
        from transformers import Trainer

        class _WT(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, **kw):
                labels  = inputs.pop("labels")
                outputs = model(**inputs)
                loss    = nn.CrossEntropyLoss(
                    weight=class_weights_tensor.to(outputs.logits.device),
                    label_smoothing=label_smoothing,
                )(outputs.logits, labels)
                return (loss, outputs) if return_outputs else loss

            def create_optimizer(self):
                if encoder_params is not None and head_params is not None:
                    from torch.optim import AdamW as _AdamW
                    self.optimizer = _AdamW([
                        {"params": encoder_params, "lr": encoder_lr, "weight_decay": weight_decay},
                        {"params": head_params,    "lr": head_lr,    "weight_decay": weight_decay},
                    ])
                    return self.optimizer
                return super().create_optimizer()

        return _WT(**kwargs)


def train_t1(tr, val, test_df, model_dir, out_dir,
             model_name="pysentimiento/robertuito-base-uncased",
             epochs=20, batch_size=32, grad_accum=1,
             lr=None, head_lr=1e-4, max_len=128,
             warmup_ratio=0.20, label_smoothing=0.1,
             patience=5, use_compile=True, grad_ckpt=False,
             freeze_encoder_epochs=2):
    """
    Fine-tune the T1 text transformer with layer-wise LR and optional freeze-then-unfreeze.

    freeze_encoder_epochs: keep the encoder frozen for the first N epochs so only the
      classification head is trained. This prevents large gradients from a randomly
      initialized head from damaging the pretrained encoder early on. Set to 0 to disable.

    lr=None triggers auto-detection based on model size:
      <=110M params  → 5e-6
      >110M params   → 2e-6  (larger models overfit with higher LR)
    """
    import torch
    from datasets import Dataset as HFDataset
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer,
        DataCollatorWithPadding, EarlyStoppingCallback, TrainingArguments,
    )

    device, _, bf16, fp16 = get_device_and_precision()

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model     = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, ignore_mismatched_sizes=True)

    # Auto-detect LR based on model size
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    if lr is None:
        lr = 2e-6 if n_params > 110 else 5e-6
        print(f"  LR auto-detected: {lr}  ({n_params:.0f}M params)")

    print("\n" + "═"*66)
    print(f"  T1 — {model_name}")
    print(f"  encoder_lr={lr}  head_lr={head_lr}  epochs={epochs}  "
          f"batch={batch_size}  max_len={max_len}  patience={patience}")
    print(f"  warmup={warmup_ratio}  smoothing={label_smoothing}  "
          f"params={n_params:.0f}M  bf16={bf16}  fp16={fp16}")
    print("═"*66)

    if grad_ckpt:
        model.gradient_checkpointing_enable()
    if use_compile and device == "cuda":
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("  torch.compile : ON")
        except Exception as e:
            print(f"  torch.compile : not available ({e})")

    # Separate encoder and head parameters for layer-wise LR
    head_keys = {"classifier.dense.weight", "classifier.dense.bias",
                 "classifier.out_proj.weight", "classifier.out_proj.bias"}
    enc_params, hd_params = [], []
    for n, p in model.named_parameters():
        (hd_params if any(h in n for h in head_keys) else enc_params).append(p)
    print(f"  Params encoder={sum(p.numel() for p in enc_params):,}  "
          f"head={sum(p.numel() for p in hd_params):,}")

    # Optionally freeze encoder for the first N epochs
    if freeze_encoder_epochs > 0:
        for p in enc_params:
            p.requires_grad_(False)
        print(f"  Encoder FROZEN for the first {freeze_encoder_epochs} epochs")

        from transformers import TrainerCallback
        class UnfreezeCallback(TrainerCallback):
            def __init__(self, unfreeze_epoch, enc_params_ref, lr_ref):
                self.unfreeze_epoch = unfreeze_epoch
                self.enc_params    = enc_params_ref
                self.lr            = lr_ref
                self.unfrozen      = False
            def on_epoch_begin(self, args, state, control, **kwargs):
                if not self.unfrozen and state.epoch >= self.unfreeze_epoch:
                    for p in self.enc_params:
                        p.requires_grad_(True)
                    self.unfrozen = True
                    print(f"\n  Encoder UNFROZEN at epoch {state.epoch:.0f}  (lr={self.lr})")
        _unfreeze_cb = UnfreezeCallback(freeze_encoder_epochs, enc_params, lr)
    else:
        _unfreeze_cb = None

    # Compute class weights to handle imbalance
    yl = tr["label_id"].values.tolist()
    nt, n0, n1 = len(yl), max(yl.count(0), 1), max(yl.count(1), 1)
    cw = torch.tensor([nt/(2*n0), nt/(2*n1)], dtype=torch.float32)
    print(f"  Class weights → 0:{cw[0]:.3f}  1:{cw[1]:.3f}")

    def tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_len, padding=False)

    def to_hf(df, with_label=True):
        d = {"text": list(df["texto_clean"].values)}
        if with_label:
            d["label"] = list(df["label_id"].values.astype(int))
        ds = HFDataset.from_dict(d)
        return ds.map(tok, batched=True, remove_columns=["text"], desc="  Tokenizing")

    train_ds = to_hf(tr)
    val_ds   = to_hf(val)
    test_ds  = to_hf(test_df, with_label=False)
    collator = DataCollatorWithPadding(tokenizer,
                   pad_to_multiple_of=8 if (fp16 or bf16) else None)

    def metrics(ep):
        return {"f1_macro": float(f1_score(ep[1], ep[0].argmax(-1), average="macro"))}

    nw = min(4, os.cpu_count() or 1) if device != "cpu" else 0

    training_args = TrainingArguments(
        output_dir=str(model_dir/"t1_ckpts"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size*2,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        weight_decay=0.05, warmup_ratio=warmup_ratio,
        lr_scheduler_type="cosine", max_grad_norm=0.5,
        fp16=fp16, bf16=bf16,
        eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro", greater_is_better=True,
        save_total_limit=2,
        dataloader_num_workers=nw, dataloader_pin_memory=(device=="cuda"),
        logging_strategy="steps", logging_steps=10,
        report_to="none", seed=SEED, data_seed=SEED,
    )

    _cbs = [EarlyStoppingCallback(early_stopping_patience=patience)]
    if _unfreeze_cb is not None:
        _cbs.append(_unfreeze_cb)

    trainer = WeightedTrainer.make(
        class_weights_tensor=cw, label_smoothing=label_smoothing,
        encoder_params=enc_params, head_params=hd_params,
        encoder_lr=lr, head_lr=head_lr, weight_decay=0.05,
        model=model, args=training_args,
        train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=collator, compute_metrics=metrics,
        callbacks=_cbs,
    )

    train_result = trainer.train()
    best_dir     = str(model_dir/"transformer_texto")
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)
    (Path(best_dir)/"base_model_name.txt").write_text(model_name)
    print(f"\n  T1 model saved: {best_dir}")

    # Parse epoch-level history from HF trainer logs
    history_t1 = []
    train_loss_by_ep = {}
    for e in trainer.state.log_history:
        if "loss" in e and "eval_loss" not in e:
            ep = int(e.get("epoch", 0))
            train_loss_by_ep.setdefault(ep, []).append(float(e["loss"]))
    for e in trainer.state.log_history:
        if "eval_f1_macro" in e:
            ep = round(e.get("epoch", 0), 1)
            tl = float(np.mean(train_loss_by_ep.get(int(ep), [0]))) or None
            history_t1.append({
                "epoch":      ep,
                "eval_f1":    round(e["eval_f1_macro"], 4),
                "eval_loss":  round(e.get("eval_loss", 0), 4),
                "train_loss": round(tl, 4) if tl else None,
            })

    # Get val and test probabilities
    proba_val  = _softmax(trainer.predict(val_ds).predictions)
    best_thr   = tune_threshold(proba_val, val["label_id"].values)
    y_pred_val = (proba_val[:, 1] >= best_thr).astype(int)
    best_f1    = float(f1_score(val["label_id"].values, y_pred_val, average="macro"))
    evaluate(y_pred_val, val["label_id"].values, "T1_Transformer_tuned")

    np.save(model_dir/"proba_val_t1.npy",  proba_val)

    proba_test = _softmax(trainer.predict(test_ds).predictions)
    np.save(model_dir/"proba_test_t1.npy", proba_test)

    labels_t1 = [id_to_submit(int(p)) for p in (proba_test[:, 1] >= best_thr).astype(int)]
    pd.DataFrame({"id": test_df["id"].values, "label_t1": labels_t1}).to_csv(
        out_dir/"pred_test_t1.csv", index=False)
    print(f"  pred_test_t1.csv  dist={pd.Series(labels_t1).value_counts().to_dict()}")

    pd.DataFrame(trainer.state.log_history).to_csv(out_dir/"history_t1_raw.csv", index=False)
    json.dump({
        "f1_macro_val": round(best_f1, 4), "model": model_name,
        "threshold": round(best_thr, 4),
        "epochs_trained": round(trainer.state.epoch, 1),
        "runtime_s": round(train_result.metrics["train_runtime"], 1),
        "encoder_lr": lr, "head_lr": head_lr, "history": history_t1,
    }, open(out_dir/"metrics_t1.json", "w"), indent=2)

    return proba_val, proba_test, best_f1, best_thr, history_t1


# ──────────────────────────────────────────────────────────────────────────────
# T2 TEXT ENCODER — fine-tuned RoBERTuito CLS (frozen)
# ──────────────────────────────────────────────────────────────────────────────

def encode_text_roberta_cls(texts, model_dir, device,
                             cache_file=None, recalcular=False,
                             batch_size=64, max_len=128):
    """
    Extract CLS token from the fine-tuned T1 RoBERTuito (frozen weights).
    Cache is invalidated automatically if the base model changes.
    """
    base_name_f  = model_dir / "base_model_name.txt"
    cache_tag_f  = (cache_file.parent / (cache_file.stem + "_model.txt")
                    if cache_file else None)

    if not recalcular and cache_file and cache_file.exists():
        if (cache_tag_f and cache_tag_f.exists() and base_name_f.exists() and
                cache_tag_f.read_text().strip() != base_name_f.read_text().strip()):
            print("  T1 model changed — invalidating text cache for T2.")
            recalcular = True
        if not recalcular:
            arr = np.load(cache_file)
            print(f"  Loaded CLS cache: {cache_file.name}  shape={arr.shape}")
            return arr

    import torch
    from transformers import AutoModel, AutoTokenizer

    label = base_name_f.read_text().strip() if base_name_f.exists() else str(model_dir)
    print(f"\n  Encoding text with RoBERTuito CLS [{model_dir.name}  {label}]...")
    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    rob = AutoModel.from_pretrained(model_dir).to(device)
    rob.eval()
    for p in rob.parameters():
        p.requires_grad_(False)

    embs, tl = [], list(texts)
    with torch.no_grad():
        for i in range(0, len(tl), batch_size):
            enc = tok(tl[i:i+batch_size], truncation=True, max_length=max_len,
                      padding=True, return_tensors="pt").to(device)
            embs.append(rob(**enc).last_hidden_state[:, 0, :].cpu().float().numpy())

    result = np.concatenate(embs, axis=0)
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, result)
        if cache_tag_f and base_name_f.exists():
            cache_tag_f.write_text(base_name_f.read_text().strip())
        print(f"  Cache saved: {cache_file}  shape={result.shape}")
    return result


def encode_text_sbert(texts, device,
                       model_name="paraphrase-multilingual-mpnet-base-v2",
                       cache_file=None, recalcular=False, batch_size=128):
    """
    Split-agnostic sentence encoder.
    Automatically falls back to AutoModel mean pooling if model_name is a local path
    or if SentenceTransformer is not available.
    """
    if not recalcular and cache_file and cache_file.exists():
        arr = np.load(cache_file)
        print(f"  Loaded text cache ({model_name.split('/')[-1]}): {cache_file.name}  shape={arr.shape}")
        return arr

    import os as _os
    is_local = _os.path.isdir(model_name)

    if not is_local:
        try:
            from sentence_transformers import SentenceTransformer
            print(f"  Encoding with SentenceTransformer [{model_name}]...")
            sbert  = SentenceTransformer(model_name, device=device)
            result = sbert.encode(list(texts), batch_size=batch_size,
                                  show_progress_bar=True, convert_to_numpy=True,
                                  normalize_embeddings=True)
            if cache_file:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_file, result)
                print(f"  Cache saved: {cache_file}  shape={result.shape}")
            return result
        except Exception as e:
            print(f"  SentenceTransformer failed ({e}) — falling back to AutoModel mean pooling")

    # AutoModel mean pooling for local paths and non-ST models
    import torch
    from transformers import AutoModel, AutoTokenizer
    label = _os.path.basename(model_name) if is_local else model_name
    print(f"  Encoding with AutoModel mean pooling [{label}]...")
    tok = AutoTokenizer.from_pretrained(model_name)
    mod = AutoModel.from_pretrained(model_name).to(device)
    mod.eval()
    for p in mod.parameters(): p.requires_grad_(False)
    embs, tl = [], list(texts)
    with torch.no_grad():
        for i in range(0, len(tl), batch_size):
            enc  = tok(tl[i:i+batch_size], truncation=True, max_length=128,
                       padding=True, return_tensors="pt").to(device)
            out  = mod(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            mean = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)
            embs.append(mean.cpu().float().numpy())
    result = np.concatenate(embs)
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, result)
        print(f"  Cache saved: {cache_file}  shape={result.shape}")
    return result


# ──────────────────────────────────────────────────────────────────────────────
# AUDIO ENCODER — WAV2VEC2
# ──────────────────────────────────────────────────────────────────────────────

def encode_audio_wav2vec2(ids, audio_dir, device,
                           model_name="jonatasgrosman/wav2vec2-large-xlsr-53-spanish",
                           cache_file=None, recalcular=False):
    if not recalcular and cache_file and cache_file.exists():
        arr = np.load(cache_file)
        print(f"  Loaded audio cache: {cache_file.name}  shape={arr.shape}")
        return arr

    import torch, torchaudio
    from tqdm import tqdm
    from transformers import Wav2Vec2Model, Wav2Vec2Processor

    print(f"\n  Wav2Vec2 [{model_name}] on {device}...")
    proc  = Wav2Vec2Processor.from_pretrained(model_name)
    amod  = Wav2Vec2Model.from_pretrained(model_name).to(device)
    amod.eval()
    SR    = 16_000
    hsz   = amod.config.hidden_size
    feats = []

    for uid in tqdm(ids, desc="  Audio", ncols=80):
        fp = audio_dir / f"{uid}.flac"
        if not fp.exists():
            feats.append(np.zeros(hsz, dtype=np.float32)); continue
        try:
            wav, sr = torchaudio.load(fp)
            if sr != SR:
                wav = torchaudio.functional.resample(wav, sr, SR)
            wav = wav.mean(0).numpy()
            inp = proc(wav, sampling_rate=SR, return_tensors="pt", padding=True)
            inp = {k: v.to(device) for k, v in inp.items()}
            with torch.inference_mode():
                h = amod(**inp).last_hidden_state
            feats.append(h.mean(1).squeeze().cpu().float().numpy())
        except Exception as exc:
            print(f"\n    Error {uid}: {exc}")
            feats.append(np.zeros(hsz, dtype=np.float32))

    arr = np.stack(feats).astype(np.float32)
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, arr)
        print(f"  Audio cache saved: {cache_file}  shape={arr.shape}")
    return arr


# ──────────────────────────────────────────────────────────────────────────────
# ACOUSTIC FEATURES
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


def load_acoustic_features(ids, parquet_path, split_name=""):
    if not parquet_path.exists():
        print(f"  Parquet not found: {parquet_path}  → using zeros")
        return np.zeros((len(ids), len(ACOUSTIC_FEATURES)), dtype=np.float32)
    df  = pd.read_parquet(parquet_path)
    df["id"] = df["id"].astype(str)
    av  = [c for c in ACOUSTIC_FEATURES if c in df.columns]
    mis = [c for c in ACOUSTIC_FEATURES if c not in df.columns]
    if mis:
        print(f"  Missing features: {mis}")
    res = df.set_index("id")[av].reindex([str(i) for i in ids]).fillna(0.0).values.astype(np.float32)
    if mis:
        res = np.concatenate([res, np.zeros((len(ids), len(mis)), dtype=np.float32)], axis=1)
    print(f"  Acoustic {split_name}: shape={res.shape}  ({len(av)}/{len(ACOUSTIC_FEATURES)} cols)")
    return res


def normalize_and_concat(X_txt_tr, X_txt_val, X_txt_test,
                          X_aud_tr, X_aud_val, X_aud_test,
                          X_acust_tr=None, X_acust_val=None, X_acust_test=None,
                          robust_scaler=True, model_dir=None):
    from sklearn.preprocessing import RobustScaler, StandardScaler

    print("\n  Audio stats BEFORE normalization:"); _fstats("audio_train_raw", X_aud_tr)
    X_aud_all = np.concatenate([X_aud_tr, X_aud_val, X_aud_test])
    sc_aud = StandardScaler(); sc_aud.fit(X_aud_all)
    X_aud_tr  = sc_aud.transform(X_aud_tr)
    X_aud_val = sc_aud.transform(X_aud_val)
    X_aud_test= sc_aud.transform(X_aud_test)
    print("  Audio stats AFTER normalization:"); _fstats("audio_train_norm", X_aud_tr)

    pts_tr, pts_val, pts_test = [X_txt_tr,X_aud_tr], [X_txt_val,X_aud_val], [X_txt_test,X_aud_test]
    sc_acust = None
    if X_acust_tr is not None:
        print("\n  Acoustic stats BEFORE normalization:"); _fstats("acust_train_raw", X_acust_tr)
        X_ac_all = np.concatenate([X_acust_tr, X_acust_val, X_acust_test])
        sc_acust = (RobustScaler(quantile_range=(5.0,95.0)) if robust_scaler
                    else StandardScaler())
        print(f"  {'RobustScaler(q=5-95)' if robust_scaler else 'StandardScaler'} for acoustics")
        sc_acust.fit(X_ac_all)
        X_acust_tr  = sc_acust.transform(X_acust_tr)
        X_acust_val = sc_acust.transform(X_acust_val)
        X_acust_test= sc_acust.transform(X_acust_test)
        print("  Acoustic stats AFTER normalization:"); _fstats("acust_train_norm", X_acust_tr)
        pts_tr.append(X_acust_tr); pts_val.append(X_acust_val); pts_test.append(X_acust_test)

    if model_dir:
        pickle.dump(sc_aud, open(model_dir/"scaler_aud.pkl","wb"))
        if sc_acust:
            pickle.dump(sc_acust, open(model_dir/"scaler_acust.pkl","wb"))

    X_tr  = np.concatenate(pts_tr,  axis=1).astype(np.float32)
    X_val = np.concatenate(pts_val, axis=1).astype(np.float32)
    X_te  = np.concatenate(pts_test,axis=1).astype(np.float32)
    print(f"\n  Multimodal features: tr={X_tr.shape}  val={X_val.shape}  test={X_te.shape}")
    return X_tr, X_val, X_te


# ──────────────────────────────────────────────────────────────────────────────
# FUSIONNET v4 — modal attention + normalized skip connection
# ──────────────────────────────────────────────────────────────────────────────

class FusionNet:
    """
    Multimodal fusion network, v4.

    Key changes over v3:
      - Modal attention (--t2-modal-attention): instead of concatenating projections
        directly, learns a per-sample softmax weight over modalities. This lets the
        model decide how much to trust text vs audio vs acoustics on a per-sample basis.

      - Normalized skip connection: the skip now goes through LayerNorm before being
        added to block1's output, preventing the linear skip from dominating and
        making block1 learn more useful interactions.

    Best empirical config (runs 3-21):
        txt_proj=128  aud_proj=256  txt_dropout=0.5
        hidden_dim=128  dropout=0.55/0.50  wd=0.10
        → T2 test F1=0.696
    """

    def __init__(self, dim_txt, dim_aud, device, autocast_dtype=None,
                 use_compile=True, dim_acust=0, hidden_dim=128,
                 txt_proj_dim=128, aud_proj_dim=256, acust_proj_dim=128,
                 txt_dropout=0.5, dropout1=0.55, dropout2=0.50,
                 modal_attention=False):
        import torch, torch.nn as nn
        self.device = device
        self.autocast_dtype = autocast_dtype
        self.use_autocast   = autocast_dtype is not None and device == "cuda"
        self.dim_acust      = dim_acust
        hd = hidden_dim

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.modal_attention = modal_attention
                self.txt_drop  = nn.Dropout(txt_dropout) if txt_dropout > 0 else nn.Identity()
                self.txt_proj  = nn.Sequential(nn.Linear(dim_txt, txt_proj_dim), nn.GELU())
                self.aud_proj  = nn.Sequential(nn.Linear(dim_aud, aud_proj_dim), nn.GELU())

                if dim_acust > 0:
                    self.acust_proj = nn.Sequential(nn.Linear(dim_acust, acust_proj_dim), nn.GELU())
                else:
                    self.acust_proj = None

                if modal_attention:
                    proj_dim = txt_proj_dim
                    self.aud_align   = nn.Linear(aud_proj_dim, proj_dim)
                    self.acust_align = nn.Linear(acust_proj_dim, proj_dim) if dim_acust > 0 else None
                    self.attn_gate = nn.Linear(proj_dim, 1, bias=False)
                    fi = proj_dim
                else:
                    fi = txt_proj_dim + aud_proj_dim
                    if dim_acust > 0:
                        fi += acust_proj_dim

                self.block1 = nn.Sequential(
                    nn.Linear(fi, hd), nn.BatchNorm1d(hd),
                    nn.GELU(), nn.Dropout(dropout1))
                self.skip     = nn.Linear(fi, hd)
                self.skip_ln  = nn.LayerNorm(hd)
                self.block2   = nn.Sequential(
                    nn.Linear(hd, hd // 2), nn.BatchNorm1d(hd // 2),
                    nn.GELU(), nn.Dropout(dropout2))
                self.out = nn.Linear(hd // 2, 2)

            def forward(self, xt, xa, xac=None):
                pt = self.txt_proj(self.txt_drop(xt))
                pa = self.aud_proj(xa)

                if self.modal_attention:
                    pa_a = self.aud_align(pa)
                    modals = [pt, pa_a]
                    if self.acust_proj is not None and xac is not None:
                        pac = self.acust_proj(xac)
                        pac_a = self.acust_align(pac)
                        modals.append(pac_a)
                    stack   = torch.stack(modals, dim=1)
                    scores  = self.attn_gate(stack)
                    weights = torch.softmax(scores, dim=1)
                    f = (weights * stack).sum(dim=1)
                else:
                    parts = [pt, pa]
                    if self.acust_proj is not None and xac is not None:
                        parts.append(self.acust_proj(xac))
                    f = torch.cat(parts, dim=-1)

                h = self.block1(f) + self.skip_ln(self.skip(f))
                return self.out(self.block2(h))

        self.model = _Net().to(device)
        np_ = sum(p.numel() for p in self.model.parameters())
        if use_compile and device == "cuda":
            try:
                self.model = torch.compile(self.model, mode="reduce-overhead")
                print("  torch.compile FusionNet : ON")
            except Exception: pass
        mode_str = "modal-attention" if modal_attention else "concat"
        print(f"  FusionNet v4 [{mode_str}] → "
              f"txt={dim_txt}→{txt_proj_dim}(drop={txt_dropout}) "
              f"aud={dim_aud}→{aud_proj_dim} acust={dim_acust}→{acust_proj_dim} "
              f"hidden={hd} dp={dropout1}/{dropout2} params={np_:,}")

    def _split(self, X, dt, da):
        return X[:,:dt], X[:,dt:dt+da], (X[:,dt+da:] if self.dim_acust > 0 else None)

    def fit(self, X_tr, y_tr, X_val, y_val,
            epochs=60, batch_size=64, lr=1e-4, patience=7,
            dim_txt=768, dim_aud=1024, dup_ids_tr=None,
            scheduler_type="cosine", weight_decay=0.05,
            label_smooth=0.05):
        import torch, torch.nn as nn
        from torch.optim import AdamW
        from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
        from torch.utils.data import DataLoader, TensorDataset
        from tqdm import tqdm

        # Upweight ambiguous (duplicate) samples
        sw = np.ones(len(y_tr), dtype=np.float32)
        if dup_ids_tr:
            sw[list(dup_ids_tr)] = 2.0
            print(f"  Upweighting {len(dup_ids_tr)} duplicate samples (x2)")

        Xtr_t = torch.tensor(X_tr, dtype=torch.float32)
        ytr_t = torch.tensor(y_tr, dtype=torch.long)
        sw_t  = torch.tensor(sw,   dtype=torch.float32)
        Xv_t  = torch.tensor(X_val,dtype=torch.float32).to(self.device)

        nw = min(4, os.cpu_count() or 1) if self.device != "cpu" else 0
        loader = DataLoader(TensorDataset(Xtr_t, ytr_t, sw_t),
                            batch_size=batch_size, shuffle=True,
                            num_workers=nw, pin_memory=(self.device=="cuda"))

        yl = y_tr.tolist()
        nt, n0, n1 = len(yl), max(yl.count(0),1), max(yl.count(1),1)
        w0, w1 = nt/(2*n0), nt/(2*n1)
        print(f"  Class weights → 0:{w0:.3f}  1:{w1:.3f}  label_smooth={label_smooth}")
        crit = nn.CrossEntropyLoss(
            weight=torch.tensor([w0,w1], dtype=torch.float32, device=self.device),
            label_smoothing=label_smooth,
            reduction="none")

        opt = AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        if scheduler_type == "plateau":
            sch = ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3, min_lr=lr*0.01)
            print("  Scheduler: ReduceLROnPlateau(factor=0.5, patience=3)")
        else:
            sch = CosineAnnealingLR(opt, T_max=epochs, eta_min=lr*0.01)
            print("  Scheduler: CosineAnnealingLR")

        best_f1, best_state, no_imp = 0.0, None, 0
        self._dt, self._da = dim_txt, dim_aud
        history = []

        for ep in range(1, epochs+1):
            self.model.train()
            tot_loss = 0.0
            pbar = tqdm(loader, desc=f"  Epoch {ep:>3}/{epochs}", leave=False, ncols=90)
            for Xb, yb, swb in pbar:
                Xb, yb, swb = Xb.to(self.device), yb.to(self.device), swb.to(self.device)
                xt, xa, xac = self._split(Xb, dim_txt, dim_aud)
                if xac is not None: xac = xac.to(self.device)
                opt.zero_grad()
                if self.use_autocast:
                    with torch.autocast(device_type="cuda", dtype=self.autocast_dtype):
                        lg = self.model(xt, xa, xac)
                        loss = (crit(lg, yb)*swb).mean()
                else:
                    lg   = self.model(xt, xa, xac)
                    loss = (crit(lg, yb)*swb).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                tot_loss += loss.item()
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            self.model.eval()
            with torch.inference_mode():
                xt_v, xa_v, xac_v = self._split(Xv_t, dim_txt, dim_aud)
                if xac_v is not None: xac_v = xac_v.to(self.device)
                if self.use_autocast:
                    with torch.autocast(device_type="cuda", dtype=self.autocast_dtype):
                        lv = self.model(xt_v, xa_v, xac_v)
                else:
                    lv = self.model(xt_v, xa_v, xac_v)

            f1v  = float(f1_score(y_val, lv.argmax(-1).cpu().numpy(), average="macro"))
            avl  = tot_loss / len(loader)
            clr  = opt.param_groups[0]["lr"]
            history.append({"epoch": ep, "train_loss": round(avl,4),
                             "f1_macro_val": round(f1v,4), "lr": round(clr,8)})
            tag  = " <- best" if f1v > best_f1 else ""
            print(f"  Epoch {ep:>3}/{epochs}  loss={avl:.4f}  F1-val={f1v:.4f}  lr={clr:.2e}{tag}")

            if f1v > best_f1:
                best_f1    = f1v
                best_state = {k.replace("_orig_mod.",""): v.cpu().clone()
                               for k, v in self.model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1

            if scheduler_type == "plateau":
                sch.step(f1v)
            else:
                sch.step()

            if no_imp >= patience:
                print(f"  Early stopping at epoch {ep}  (patience={patience})")
                break

        self.model.load_state_dict(best_state, strict=False)
        self.best_f1, self.history = best_f1, history
        print(f"\n  Best T2 F1-macro val: {best_f1:.4f}")
        return self

    def predict_proba(self, X, dim_txt=None, dim_aud=None):
        import torch, torch.nn.functional as F
        dt, da = dim_txt or self._dt, dim_aud or self._da
        self.model.eval()
        Xt = torch.tensor(X, dtype=torch.float32).to(self.device)
        xt, xa, xac = self._split(Xt, dt, da)
        if xac is not None: xac = xac.to(self.device)
        with torch.inference_mode():
            if self.use_autocast:
                with torch.autocast(device_type="cuda", dtype=self.autocast_dtype):
                    lg = self.model(xt, xa, xac)
            else:
                lg = self.model(xt, xa, xac)
        return F.softmax(lg, dim=-1).cpu().float().numpy()

    def predict(self, X, threshold=0.5, dim_txt=None, dim_aud=None):
        return (self.predict_proba(X, dim_txt, dim_aud)[:, 1] >= threshold).astype(int)

    def save(self, path):
        import torch
        torch.save({k.replace("_orig_mod.",""): v
                    for k, v in self.model.state_dict().items()}, path)
        print(f"  FusionNet saved: {path}")


# ──────────────────────────────────────────────────────────────────────────────
# ENSEMBLE — LOGISTIC STACKING
# ──────────────────────────────────────────────────────────────────────────────

def ensemble_stacking(pv1, pv2, y_val, pt1, pt2):
    from sklearn.linear_model import LogisticRegression
    Xvs = np.hstack([pv1, pv2]); Xts = np.hstack([pt1, pt2])
    clf = LogisticRegression(C=1.0, max_iter=500, random_state=SEED,
                              class_weight="balanced")
    clf.fit(Xvs, y_val)
    pev = clf.predict_proba(Xvs); pet = clf.predict_proba(Xts)
    f1e = float(f1_score(y_val, pev.argmax(1), average="macro"))
    c   = clf.coef_[0]
    print(f"\n  Ensemble stacking → F1-macro-val={f1e:.4f}")
    print(f"  Coef: T1_no={c[0]:.3f}  T1_si={c[1]:.3f}  "
          f"T2_no={c[2]:.3f}  T2_si={c[3]:.3f}")
    return clf, pev, pet


# ──────────────────────────────────────────────────────────────────────────────
# T2 — MULTIMODAL
# ──────────────────────────────────────────────────────────────────────────────

def get_duplicate_ids(train_df):
    col = "texto_clean" if "texto_clean" in train_df.columns else "transcripcion"
    grp = train_df.groupby(col)["label_id"].nunique()
    amb = set(grp[grp > 1].index)
    ids = set(train_df.loc[train_df[col].isin(amb), "id"].astype(str))
    print(f"\n  Ambiguous pairs: {len(amb)} texts → {len(ids)} samples")
    return ids


def train_t2(tr, val, test_df, model_dir, out_dir, t1_model_dir,
             audio_model="jonatasgrosman/wav2vec2-large-xlsr-53-spanish",
             epochs=60, batch_size=128, lr=1e-4, patience=7,
             robust_scaler=True, use_wav2vec2=True, use_acoustic=True,
             recalcular_audio=False, recalcular_texto=False,
             use_compile=True, t1_max_len=128,
             hidden_dim=128, scheduler_type="cosine",
             txt_proj_dim=128, aud_proj_dim=256, acust_proj_dim=128,
             txt_dropout=0.5, dropout1=0.55, dropout2=0.50,
             weight_decay=0.10, txt_mode="mean4",
             txt_model="paraphrase-multilingual-mpnet-base-v2",
             label_smooth=0.05, modal_attention=False):

    device, ac_dtype, bf16, fp16 = get_device_and_precision()
    print("\n" + "═"*66)
    print("  T2 — FusionNet multimodal")
    print(f"  lr={lr}  epochs={epochs}  patience={patience}  batch={batch_size}")
    print(f"  hidden={hidden_dim}  txt_proj={txt_proj_dim}  aud_proj={aud_proj_dim}  "
          f"txt_drop={txt_dropout}  dp={dropout1}/{dropout2}")
    print(f"  txt_mode={txt_mode}  scheduler={scheduler_type}  wd={weight_decay}")
    print(f"  robust_scaler={robust_scaler}  wav2vec2={use_wav2vec2}  acoustic={use_acoustic}")
    print("═"*66)

    dup_all  = get_duplicate_ids(pd.concat([tr, val]).reset_index(drop=True))
    dup_tr   = {i for i, uid in enumerate(tr["id"].astype(str)) if uid in dup_all}

    aud_slug = audio_model.replace("/","_")
    t1_dir   = t1_model_dir / "transformer_texto"
    use_rob  = t1_dir.exists()

    txt_model_slug = txt_model.replace("/","_").replace("-","_")[:30]
    slug_txt = f"t1_{txt_mode}" if (use_rob and txt_mode != "sbert") else f"sbert_{txt_model_slug}"
    def tc(sp): return CACHE_DIR / f"txt_{slug_txt}_{sp}.npy"
    def ac(sp): return CACHE_DIR / f"aud_{aud_slug}_{sp}.npy"

    print(f"\n  txt_model : {txt_model}")

    # Text encoding
    print("\n" + "─"*66); print(f"  TEXT ENCODER  [{txt_mode}  {txt_model.split('/')[-1]}]"); print("─"*66)
    if use_rob and txt_mode in ("cls", "mean", "mean4"):
        from config import CACHE_DIR as _cd
        if txt_mode == "cls":
            X_txt_tr   = encode_text_roberta_cls(tr["texto_clean"].values,      t1_dir, device, tc("train"), recalcular_texto, max_len=t1_max_len)
            X_txt_val  = encode_text_roberta_cls(val["texto_clean"].values,     t1_dir, device, tc("val"),   recalcular_texto, max_len=t1_max_len)
            X_txt_test = encode_text_roberta_cls(test_df["texto_clean"].values, t1_dir, device, tc("test"),  recalcular_texto, max_len=t1_max_len)
        else:
            # mean or mean4 — try loading from the search module, fall back to cls
            try:
                import importlib.util, sys as _sys
                spec = importlib.util.spec_from_file_location(
                    "search_t2", Path(__file__).parent / "06_search_t2.py")
                _m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(_m)
                fn  = _m.encode_text_mean4 if txt_mode == "mean4" else _m.encode_text_mean
                X_txt_tr   = fn(tr["texto_clean"].values,      t1_dir, device, tc("train"), recalcular_texto, max_len=t1_max_len)
                X_txt_val  = fn(val["texto_clean"].values,     t1_dir, device, tc("val"),   recalcular_texto, max_len=t1_max_len)
                X_txt_test = fn(test_df["texto_clean"].values, t1_dir, device, tc("test"),  recalcular_texto, max_len=t1_max_len)
                print(f"  Loaded {txt_mode} encoder from 06_search_t2.py")
            except Exception as e:
                print(f"  Could not load {txt_mode} encoder ({e}) — falling back to cls")
                X_txt_tr   = encode_text_roberta_cls(tr["texto_clean"].values,      t1_dir, device, tc("train"), recalcular_texto, max_len=t1_max_len)
                X_txt_val  = encode_text_roberta_cls(val["texto_clean"].values,     t1_dir, device, tc("val"),   recalcular_texto, max_len=t1_max_len)
                X_txt_test = encode_text_roberta_cls(test_df["texto_clean"].values, t1_dir, device, tc("test"),  recalcular_texto, max_len=t1_max_len)
    else:
        print(f"  Encoder: {txt_model} (txt_mode=sbert or T1 not found)")
        X_txt_tr   = encode_text_sbert(tr["texto_clean"].values,      device, txt_model, tc("train"), recalcular_texto)
        X_txt_val  = encode_text_sbert(val["texto_clean"].values,     device, txt_model, tc("val"),   recalcular_texto)
        X_txt_test = encode_text_sbert(test_df["texto_clean"].values, device, txt_model, tc("test"),  recalcular_texto)

    # Audio encoding
    print("\n" + "─"*66); print("  AUDIO ENCODER"); print("─"*66)
    if use_wav2vec2:
        X_aud_tr   = encode_audio_wav2vec2(tr["id"].values,      TRAIN_AUDIO, device, audio_model, ac("train"), recalcular_audio)
        X_aud_val  = encode_audio_wav2vec2(val["id"].values,     TRAIN_AUDIO, device, audio_model, ac("val"),   recalcular_audio)
        X_aud_test = encode_audio_wav2vec2(test_df["id"].values, TEST_AUDIO,  device, audio_model, ac("test"),  recalcular_audio)
    else:
        print("  --no-wav2vec2: using zeros")
        X_aud_tr   = np.zeros((len(tr),     1), dtype=np.float32)
        X_aud_val  = np.zeros((len(val),    1), dtype=np.float32)
        X_aud_test = np.zeros((len(test_df),1), dtype=np.float32)

    # Acoustic features
    Xac_tr = Xac_val = Xac_test = None
    if use_acoustic:
        print("\n" + "─"*66); print("  ACOUSTIC FEATURES"); print("─"*66)
        pq_tr = CACHE_DIR/"EDA"/"audio_features_train.parquet"
        pq_te = CACHE_DIR/"EDA"/"audio_features_test.parquet"
        Xac_tr   = load_acoustic_features(tr["id"].values,      pq_tr, "train")
        Xac_val  = load_acoustic_features(val["id"].values,     pq_tr, "val")
        Xac_test = load_acoustic_features(test_df["id"].values, pq_te, "test")

    # Normalize and concatenate
    print("\n" + "─"*66); print("  NORMALIZATION"); print("─"*66)
    X_tr, X_valf, X_test = normalize_and_concat(
        X_txt_tr, X_txt_val, X_txt_test,
        X_aud_tr, X_aud_val, X_aud_test,
        Xac_tr, Xac_val, Xac_test,
        robust_scaler=robust_scaler, model_dir=model_dir,
    )

    dt = X_txt_tr.shape[1]; da = X_aud_tr.shape[1]
    dac = Xac_tr.shape[1] if Xac_tr is not None else 0

    # Train FusionNet
    print("\n" + "─"*66); print("  FUSIONNET TRAINING"); print("─"*66)
    fusion = FusionNet(dt, da, device, ac_dtype,
                        use_compile=use_compile, dim_acust=dac,
                        hidden_dim=hidden_dim,
                        txt_proj_dim=txt_proj_dim, aud_proj_dim=aud_proj_dim,
                        acust_proj_dim=acust_proj_dim,
                        txt_dropout=txt_dropout,
                        dropout1=dropout1, dropout2=dropout2,
                        modal_attention=modal_attention)
    fusion.fit(X_tr, tr["label_id"].values, X_valf, val["label_id"].values,
               epochs=epochs, batch_size=batch_size, lr=lr, patience=patience,
               dim_txt=dt, dim_aud=da, dup_ids_tr=dup_tr,
               scheduler_type=scheduler_type,
               weight_decay=weight_decay,
               label_smooth=label_smooth)

    pv2  = fusion.predict_proba(X_valf, dt, da)
    pt2  = fusion.predict_proba(X_test, dt, da)
    thr  = tune_threshold(pv2, val["label_id"].values)
    yp   = fusion.predict(X_valf, threshold=thr, dim_txt=dt, dim_aud=da)
    bf1  = float(f1_score(val["label_id"].values, yp, average="macro"))
    evaluate(yp, val["label_id"].values, "T2_FusionNet_tuned")

    fusion.save(model_dir/"fusion_net.pt")
    np.save(model_dir/"proba_val_t2.npy",  pv2)
    np.save(model_dir/"proba_test_t2.npy", pt2)

    meta = {"dim_txt":dt,"dim_aud":da,"dim_acust":dac,
            "hidden_dim":hidden_dim,"txt_proj_dim":txt_proj_dim,
            "aud_proj_dim":aud_proj_dim,"acust_proj_dim":acust_proj_dim,
            "txt_dropout":txt_dropout,"dropout1":dropout1,"dropout2":dropout2,
            "txt_mode":txt_mode,"txt_model":txt_model,
            "scheduler":scheduler_type,"weight_decay":weight_decay,
            "robust_scaler":robust_scaler,
            "txt_encoder":("roberta_"+txt_mode if (use_rob and txt_mode!="sbert")
                           else txt_model.split("/")[-1]),
            "best_threshold":thr,"f1_macro_val":round(bf1,4)}
    json.dump(meta, open(model_dir/"fusion_net_meta.json","w"), indent=2)
    pd.DataFrame(fusion.history).to_csv(out_dir/"history_t2.csv", index=False)
    json.dump({k:v for k,v in meta.items()}, open(out_dir/"metrics_t2.json","w"), indent=2)

    labs_t2 = [id_to_submit(int(p)) for p in (pt2[:,1]>=thr).astype(int)]
    pd.DataFrame({"id": test_df["id"].values, "label_t2": labs_t2}).to_csv(
        out_dir/"pred_test_t2.csv", index=False)
    print(f"  pred_test_t2.csv  dist={pd.Series(labs_t2).value_counts().to_dict()}")

    return fusion, pv2, pt2, bf1, thr, X_test, dt, da


# ──────────────────────────────────────────────────────────────────────────────
# SUBMISSION CSV — CodaBench format: id, label_t1, label_t2
# ──────────────────────────────────────────────────────────────────────────────

def build_submission(test_df, out_dir, proba_t1, thr_t1, proba_t2_or_ens, src="ensemble"):
    p1 = (proba_t1[:,1] >= thr_t1).astype(int)
    p2 = proba_t2_or_ens.argmax(1)
    l1 = [id_to_submit(int(x)) for x in p1]
    l2 = [id_to_submit(int(x)) for x in p2]
    sub = pd.DataFrame({"id": test_df["id"].values, "label_t1": l1, "label_t2": l2})
    path = out_dir / "submission.csv"
    sub.to_csv(path, index=False)
    print(f"\n  submission.csv saved: {path}")
    print(f"    label_t1 : {sub['label_t1'].value_counts().to_dict()}")
    print(f"    label_t2 ({src}) : {sub['label_t2'].value_counts().to_dict()}")
    return sub


# ──────────────────────────────────────────────────────────────────────────────
# DIAGNOSTICS — paste into results.md
# ──────────────────────────────────────────────────────────────────────────────

def print_diagnostic(attempt, args, history_t1, history_t2,
                     f1_t1, f1_t2, f1_ens=None):
    S = "═"*66
    print(f"\n{S}")
    print(f"  DIAGNOSTIC ATTEMPT {attempt}")
    print(S)

    print(f"\n  -- VAL METRICS ---------------------------------------------------")
    print(f"  T1  F1-macro val : {f1_t1:.4f}")
    print(f"  T2  F1-macro val : {f1_t2:.4f}")
    if f1_ens is not None:
        print(f"  ENS F1-macro val : {f1_ens:.4f}")

    if history_t1:
        print(f"\n  -- T1 CURVE -------------------------------------------------------")
        best = max(history_t1, key=lambda h: h["eval_f1"])
        for h in history_t1:
            tl  = f"  trloss={h['train_loss']:.4f}" if h.get("train_loss") else ""
            tag = " <- BEST" if h is best else ""
            print(f"    ep={h['epoch']:>4}  evF1={h['eval_f1']:.4f}  evloss={h['eval_loss']:.4f}{tl}{tag}")
        if best.get("train_loss"):
            print(f"  Best: ep={best['epoch']}  evF1={best['eval_f1']:.4f}  "
                  f"evloss={best['eval_loss']:.4f}  trloss={best['train_loss']:.4f}")

    if history_t2:
        print(f"\n  -- T2 CURVE -------------------------------------------------------")
        best2 = max(history_t2, key=lambda h: h["f1_macro_val"])
        for h in history_t2:
            tag = " <- BEST" if h is best2 else ""
            print(f"    ep={h['epoch']:>3}  loss={h['train_loss']:.4f}  "
                  f"F1val={h['f1_macro_val']:.4f}  lr={h['lr']:.2e}{tag}")
        last = history_t2[-1]
        bfl  = best2["f1_macro_val"]; btl = best2["train_loss"]
        gap  = round(bfl - last["f1_macro_val"], 4)
        print(f"\n  -- OVERFITTING DIAGNOSTIC T2 --------------------------------------")
        print(f"  Best ep={best2['epoch']}  F1val={bfl:.4f}  trloss={btl:.4f}")
        print(f"  Last ep={last['epoch']}  F1val={last['f1_macro_val']:.4f}  "
              f"trloss={last['train_loss']:.4f}  drop={gap:+.4f}")
        if btl < 0.35:
            print(f"  trloss<0.35 — possible memorization. Try higher dropout or smaller hidden_dim.")
        elif btl > 0.55:
            print(f"  trloss>0.55 — underfitting. Try larger hidden_dim or more epochs.")
        else:
            print(f"  trloss in reasonable range (0.35-0.55).")

    print(f"\n  -- HYPERPARAMETERS ------------------------------------------------")
    print(f"  T1  model={args.t1_modelo}")
    print(f"      lr={args.t1_lr}  head_lr={args.t1_head_lr}  "
          f"epochs={args.t1_epochs}  patience={args.t1_patience}  max_len={args.t1_max_len}")
    print(f"  T2  lr={args.t2_lr}  epochs={args.t2_epochs}  patience={args.t2_patience}  batch={args.t2_batch}")
    print(f"      txt_mode={args.t2_txt_mode}  hidden={args.t2_hidden_dim}  "
          f"txt_proj={args.t2_txt_proj}  aud_proj={args.t2_aud_proj}")
    print(f"      txt_drop={args.t2_txt_dropout}  dp={args.t2_dropout1}/{args.t2_dropout2}  "
          f"wd={args.t2_wd}  smooth={args.t2_label_smooth}  scheduler={args.t2_scheduler}  "
          f"modal_attn={args.t2_modal_attention}")
    print(f"      robust_scaler={not args.no_robust_scaler}  "
          f"wav2vec2={not args.no_wav2vec2}  acoustic={not args.no_acoustic}")
    print(S)


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="05_train_joint.py")

    parser.add_argument("--attempt",      type=str,   default="14")
    parser.add_argument("--out-dir",      type=str,   default=None)
    parser.add_argument("--model-dir",    type=str,   default=None)
    parser.add_argument("--only-t1",      action="store_true")
    parser.add_argument("--only-t2",      action="store_true")
    parser.add_argument("--no-ensemble",  action="store_true")

    # T1 args
    parser.add_argument("--t1-modelo",    type=str,   default="pysentimiento/robertuito-base-uncased")
    parser.add_argument("--t1-epochs",    type=int,   default=20)
    parser.add_argument("--t1-batch",     type=int,   default=32)
    parser.add_argument("--t1-grad-accum",type=int,   default=1)
    parser.add_argument("--t1-lr",        type=float, default=None,
                        help="Encoder LR. Default None = auto: <=110M→5e-6, >110M→2e-6")
    parser.add_argument("--t1-head-lr",   type=float, default=1e-4,
                        help="Classification head LR (default 1e-4)")
    parser.add_argument("--t1-max-len",   type=int,   default=128)
    parser.add_argument("--t1-warmup",    type=float, default=0.15)
    parser.add_argument("--t1-smoothing", type=float, default=0.1)
    parser.add_argument("--t1-patience",  type=int,   default=5)
    parser.add_argument("--t1-freeze-epochs", type=int, default=2,
                        help="Epochs to freeze encoder before unfreezing (0 to disable)")
    parser.add_argument("--t1-grad-ckpt", action="store_true")
    parser.add_argument("--no-compile",   action="store_true")

    # T2 args
    parser.add_argument("--t2-audio-model",type=str,  default="jonatasgrosman/wav2vec2-large-xlsr-53-spanish")
    parser.add_argument("--t2-epochs",     type=int,  default=60)
    parser.add_argument("--t2-batch",      type=int,  default=128)
    parser.add_argument("--t2-lr",         type=float,default=1e-4)
    parser.add_argument("--t2-patience",   type=int,  default=7)
    parser.add_argument("--t2-hidden-dim", type=int,  default=128)
    parser.add_argument("--t2-txt-proj",   type=int,  default=128)
    parser.add_argument("--t2-aud-proj",   type=int,  default=256)
    parser.add_argument("--t2-txt-dropout",type=float,default=0.5)
    parser.add_argument("--t2-dropout1",   type=float,default=0.55)
    parser.add_argument("--t2-dropout2",   type=float,default=0.50)
    parser.add_argument("--t2-wd",         type=float,default=0.10)
    parser.add_argument("--t2-label-smooth",type=float,default=0.05)
    parser.add_argument("--t2-txt-mode",   type=str,  default="mean4",
                        choices=["cls","mean","mean4","sbert"])
    parser.add_argument("--t2-txt-model",  type=str,
                        default="paraphrase-multilingual-mpnet-base-v2")
    parser.add_argument("--t2-scheduler",  type=str,  default="cosine",
                        choices=["cosine","plateau"])
    parser.add_argument("--t2-modal-attention", action="store_true",
                        help="Enable modal attention in FusionNet v4")
    parser.add_argument("--no-robust-scaler", action="store_true")
    parser.add_argument("--no-wav2vec2",   action="store_true")
    parser.add_argument("--no-acoustic",   action="store_true")
    parser.add_argument("--recompute-audio", action="store_true", dest="recalcular_audio")
    parser.add_argument("--recompute-text",  action="store_true", dest="recalcular_texto")
    parser.add_argument("--val-size",      type=float,default=0.15)

    args = parser.parse_args()

    import config as _cfg
    if args.attempt:
        base      = Path(".")
        MODEL_DIR = base/"models"/f"attempt-{args.attempt}"
        OUT_DIR   = base/"outputs"/f"attempt-{args.attempt}"
    else:
        MODEL_DIR = Path(args.model_dir) if args.model_dir else _cfg.MODEL_DIR
        OUT_DIR   = Path(args.out_dir)   if args.out_dir   else _cfg.OUT_DIR

    t1_md = MODEL_DIR/"t1"; t2_md = MODEL_DIR/"t2"
    t1_od = OUT_DIR/"t1";   t2_od = OUT_DIR/"t2"
    for d in [t1_md, t2_md, t1_od, t2_od]:
        d.mkdir(parents=True, exist_ok=True)

    print(f"\n  MODEL_DIR : {MODEL_DIR}")
    print(f"  OUT_DIR   : {OUT_DIR}")
    print(f"  Attempt   : {args.attempt}")

    train_df, test_df = load_data()

    split_path = MODEL_DIR/"split_ids.json"
    if args.only_t2 and split_path.exists():
        tr, val = load_split(train_df, split_path)
    else:
        tr, val = make_split(train_df, args.val_size)
        save_split(tr, val, split_path)

    # Phase 1 — T1
    pv1 = pt1 = None; f1_t1 = 0.0; thr1 = 0.5; hist1 = []

    if not args.only_t2:
        print("\n╔" + "═"*64 + "╗")
        print("║  PHASE 1 — T1: TEXT TRANSFORMER" + " "*31 + "║")
        print("╚" + "═"*64 + "╝")
        pv1, pt1, f1_t1, thr1, hist1 = train_t1(
            tr, val, test_df, t1_md, t1_od,
            model_name=args.t1_modelo, epochs=args.t1_epochs,
            batch_size=args.t1_batch, grad_accum=args.t1_grad_accum,
            lr=args.t1_lr, head_lr=args.t1_head_lr,
            max_len=args.t1_max_len, warmup_ratio=args.t1_warmup,
            label_smoothing=args.t1_smoothing, patience=args.t1_patience,
            use_compile=not args.no_compile, grad_ckpt=args.t1_grad_ckpt,
            freeze_encoder_epochs=args.t1_freeze_epochs,
        )
        print(f"\n  T1 done — F1-macro val: {f1_t1:.4f}  thr: {thr1:.3f}")

    if args.only_t1:
        print_diagnostic(args.attempt, args, hist1, [], f1_t1, 0.0)
        sys.exit(0)

    # Phase 2 — T2
    print("\n╔" + "═"*64 + "╗")
    print("║  PHASE 2 — T2: FUSIONNET MULTIMODAL" + " "*27 + "║")
    print("╚" + "═"*64 + "╝")
    (fusion, pv2, pt2, f1_t2, thr2,
     Xte2, dt, da) = train_t2(
        tr, val, test_df, t2_md, t2_od, t1_md,
        audio_model=args.t2_audio_model,
        epochs=args.t2_epochs, batch_size=args.t2_batch,
        lr=args.t2_lr, patience=args.t2_patience,
        robust_scaler=not args.no_robust_scaler,
        use_wav2vec2=not args.no_wav2vec2,
        use_acoustic=not args.no_acoustic,
        recalcular_audio=args.recalcular_audio,
        recalcular_texto=args.recalcular_texto,
        use_compile=not args.no_compile,
        t1_max_len=args.t1_max_len,
        hidden_dim=args.t2_hidden_dim,
        scheduler_type=args.t2_scheduler,
        txt_proj_dim=args.t2_txt_proj,
        aud_proj_dim=args.t2_aud_proj,
        acust_proj_dim=128,
        txt_dropout=args.t2_txt_dropout,
        dropout1=args.t2_dropout1,
        dropout2=args.t2_dropout2,
        weight_decay=args.t2_wd,
        txt_mode=args.t2_txt_mode,
        txt_model=args.t2_txt_model,
        label_smooth=args.t2_label_smooth,
        modal_attention=args.t2_modal_attention,
    )
    print(f"\n  T2 done — F1-macro val: {f1_t2:.4f}  thr: {thr2:.3f}")

    # Phase 3 — Ensemble
    f1_ens = None; proba_sub_t2 = pt2; src = "t2_only"

    if not args.no_ensemble:
        if pv1 is None:
            fp1, fp2 = t1_md/"proba_val_t1.npy", t1_md/"proba_test_t1.npy"
            if fp1.exists() and fp2.exists():
                pv1, pt1 = np.load(fp1), np.load(fp2)
                print(f"  Loaded T1 probabilities from {t1_md}")
            else:
                print("  T1 probabilities not found — skipping ensemble.")

        if pv1 is not None and pt1 is not None:
            print("\n╔" + "═"*64 + "╗")
            print("║  PHASE 3 — ENSEMBLE STACKING T1 + T2" + " "*26 + "║")
            print("╚" + "═"*64 + "╝")
            clf, pev, pet = ensemble_stacking(pv1, pv2, val["label_id"].values, pt1, pt2)
            f1_ens = float(f1_score(val["label_id"].values, pev.argmax(1), average="macro"))
            evaluate(pev.argmax(1), val["label_id"].values, "Ensemble_Stacking_T1+T2")
            np.save(OUT_DIR/"proba_test_ensemble.npy", pet)
            json.dump({
                "method": "logistic_stacking", "f1_val_ensemble": round(f1_ens, 4),
                "f1_val_t1": round(float(f1_score(val["label_id"].values,
                                         pv1.argmax(1), average="macro")), 4),
                "f1_val_t2": round(f1_t2, 4),
                "coef": clf.coef_[0].tolist(),
                "intercept": float(clf.intercept_[0]),
            }, open(MODEL_DIR/"ensemble_meta.json","w"), indent=2)
            proba_sub_t2 = pet; src = "ensemble"

    # Build submission file
    if pt1 is not None:
        build_submission(test_df, OUT_DIR, pt1, thr1, proba_sub_t2, src)
    else:
        print("\n  pt1 not available — submission.csv not generated (run without --only-t2).")

    print_diagnostic(args.attempt, args, hist1, fusion.history,
                     f1_t1, f1_t2, f1_ens)

    print(f"\n  Outputs : {OUT_DIR}")
    print(f"  Models  : {MODEL_DIR}")
    print(f"\n  Submission : {OUT_DIR}/submission.csv  (id, label_t1, label_t2)")
    print(f"    label_t2 source: {src}")
    print("═"*66)
