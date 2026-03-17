"""
01a_extract_audio_features.py — Extrae features acústicos de todos los audios
y los guarda en disco para analizarlos sin tener que reprocesar.

Guarda:
    data/cache/EDA/audio_features_train.parquet
    data/cache/EDA/audio_features_test.parquet

Features extraídas por audio:
  Temporales  : duracion_s, rms, zcr, silence_ratio
  Pitch (F0)  : pitch_mean, pitch_median, pitch_std, pitch_range, pitch_slope
  Espectrales : spectral_centroid, spectral_rolloff, spectral_bandwidth
  MFCCs       : mfcc_1…mfcc_13, delta_mfcc_1…13 (velocidad de cambio)
  Ritmo       : tempo, onset_strength_mean

Uso:
    python 01a_extract_audio_features.py
    python 01a_extract_audio_features.py --split test
    python 01a_extract_audio_features.py --workers 4
"""
import argparse, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

warnings.filterwarnings("ignore")

from config import (
    TRAIN_AUDIO, TEST_AUDIO, CACHE_DIR, SEED, load_data
)

# ── Config ─────────────────────────────────────────────────────────────────
TRAIN_CSV_MERGED = Path("data/train/corpus_ironia_iberlef2026_train.csv")
TARGET_SR        = 16_000     # resamplear a 16kHz (estándar ASR)
SILENCE_DB       = -40        # umbral para detectar silencio
CACHE_DIR = CACHE_DIR / "EDA"; CACHE_DIR.mkdir(exist_ok=True, parents=True)


def _load_merged_train():
    """Carga corpus_merged si existe, si no el train original."""
    if TRAIN_CSV_MERGED.exists():
        df = pd.read_csv(TRAIN_CSV_MERGED)
        print(f"  Usando corpus merged: {TRAIN_CSV_MERGED}  ({len(df)} muestras)")
    else:
        _, _ = load_data()   # solo para forzar el aviso
        from config import TRAIN_CSV
        df = pd.read_csv(TRAIN_CSV)
        print(f"  ⚠  corpus_merged.csv no encontrado, usando train original")
    df["texto_clean"] = df["transcripcion"].str.lower().str.strip()
    if "label" in df.columns:
        df["label_id"] = df["label"].map({"ironia": 1, "no_ironia": 0})
    return df


# ──────────────────────────────────────────────────────────────────────────
# EXTRACCIÓN DE FEATURES DE UN ÚNICO AUDIO
# ──────────────────────────────────────────────────────────────────────────

def extract_one(uid: str, audio_dir: Path) -> dict:
    """
    Extrae todas las features acústicas de un fichero .flac.
    Devuelve un dict con todas las métricas, o un dict de NaN si falla.
    """
    import librosa

    fpath = audio_dir / f"{uid}.flac"
    null  = {"id": uid, "error": True}

    if not fpath.exists():
        return {**null, "error_msg": "archivo no encontrado"}

    try:
        # ── Cargar y normalizar ───────────────────────────────────────────
        y, sr = librosa.load(fpath, sr=TARGET_SR, mono=True)

        # Recortar silencios inicio/fin (top_db=40 → -40dB umbral)
        y_trimmed, _ = librosa.effects.trim(y, top_db=abs(SILENCE_DB))

        # Normalización de amplitud (peak) para comparar RMS entre archivos
        peak = np.abs(y_trimmed).max()
        if peak > 0:
            y_norm = y_trimmed / peak
        else:
            return {**null, "error_msg": "audio silencioso"}

        dur = librosa.get_duration(y=y_norm, sr=TARGET_SR)
        if dur < 0.1:
            return {**null, "error_msg": "audio demasiado corto"}

        rec = {"id": uid, "error": False, "duracion_s": round(dur, 3)}

        # ── Features temporales ───────────────────────────────────────────
        rec["rms"]           = float(np.sqrt(np.mean(y_norm**2)))
        rec["zcr"]           = float(np.mean(librosa.feature.zero_crossing_rate(y_norm)))

        # Ratio de silencio: frames con energía < umbral
        frame_rms = librosa.feature.rms(y=y_norm)[0]
        rec["silence_ratio"] = float((frame_rms < 10**(SILENCE_DB/20)).mean())

        # ── Pitch (F0) ────────────────────────────────────────────────────
        f0, voiced, _ = librosa.pyin(
            y_norm,
            fmin=librosa.note_to_hz("C2"),   # ~65 Hz  (voz grave masculina)
            fmax=librosa.note_to_hz("C7"),   # ~2093 Hz (voz aguda femenina)
            sr=TARGET_SR,
        )
        f0_voiced = f0[voiced] if voiced.any() else np.array([np.nan])

        rec["pitch_mean"]   = float(np.nanmean(f0_voiced))
        rec["pitch_median"] = float(np.nanmedian(f0_voiced))
        rec["pitch_std"]    = float(np.nanstd(f0_voiced))
        rec["pitch_range"]  = float(np.nanmax(f0_voiced) - np.nanmin(f0_voiced))
        rec["voiced_ratio"] = float(voiced.sum() / max(len(voiced), 1))

        # Pendiente del pitch al final del enunciado (últimos 20% de frames)
        n_tail = max(1, int(len(f0_voiced) * 0.2))
        tail   = f0_voiced[-n_tail:]
        tail   = tail[~np.isnan(tail)]
        if len(tail) > 2:
            rec["pitch_slope_end"] = float(np.polyfit(range(len(tail)), tail, 1)[0])
        else:
            rec["pitch_slope_end"] = np.nan

        # ── Features espectrales ──────────────────────────────────────────
        rec["spectral_centroid"]   = float(np.mean(
            librosa.feature.spectral_centroid(y=y_norm, sr=TARGET_SR)))
        rec["spectral_rolloff"]    = float(np.mean(
            librosa.feature.spectral_rolloff(y=y_norm, sr=TARGET_SR, roll_percent=0.85)))
        rec["spectral_bandwidth"]  = float(np.mean(
            librosa.feature.spectral_bandwidth(y=y_norm, sr=TARGET_SR)))
        rec["spectral_flatness"]   = float(np.mean(
            librosa.feature.spectral_flatness(y=y_norm)))

        # ── MFCCs (13 coef + 13 delta) ────────────────────────────────────
        mfcc  = librosa.feature.mfcc(y=y_norm, sr=TARGET_SR, n_mfcc=13)
        dmfcc = librosa.feature.delta(mfcc)
        for j in range(13):
            rec[f"mfcc_{j+1}"]       = float(mfcc[j].mean())
            rec[f"mfcc_{j+1}_std"]   = float(mfcc[j].std())
            rec[f"delta_mfcc_{j+1}"] = float(dmfcc[j].mean())

        # ── Ritmo / prosodia ──────────────────────────────────────────────
        onset_env = librosa.onset.onset_strength(y=y_norm, sr=TARGET_SR)
        rec["onset_strength_mean"] = float(onset_env.mean())
        rec["onset_strength_std"]  = float(onset_env.std())

        tempo, _ = librosa.beat.beat_track(onset_envelope=onset_env, sr=TARGET_SR)
        rec["tempo_bpm"] = float(tempo) if np.isscalar(tempo) else float(tempo[0])

        return rec

    except Exception as exc:
        return {**null, "error_msg": str(exc)}


# ──────────────────────────────────────────────────────────────────────────
# PROCESAMIENTO EN PARALELO
# ──────────────────────────────────────────────────────────────────────────

def extract_all(df: pd.DataFrame, audio_dir: Path,
                out_path: Path, n_workers: int = 1):
    """
    Extrae features de todos los audios del DataFrame.
    Guarda progreso cada 100 audios para poder resumir si se interrumpe.
    """
    ids = df["id"].astype(str).tolist()

    # ── Reanudar si ya hay progreso ───────────────────────────────────────
    checkpoint = out_path.with_suffix(".checkpoint.parquet")
    done_ids   = set()
    existing   = []
    if checkpoint.exists():
        prev = pd.read_parquet(checkpoint)
        done_ids = set(prev["id"].astype(str))
        existing = [prev]
        print(f"  Reanudando desde checkpoint: {len(done_ids)} audios ya procesados")

    pending = [uid for uid in ids if uid not in done_ids]
    print(f"  Audios pendientes: {len(pending)} / {len(ids)}")

    results = list(existing[0].to_dict("records")) if existing else []
    batch   = []

    def _flush(batch, results):
        results.extend(batch)
        df_chk = pd.DataFrame(results)
        df_chk.to_parquet(checkpoint, index=False)
        return []

    if n_workers > 1:
        # Procesamiento paralelo
        with ProcessPoolExecutor(max_workers=n_workers) as exe:
            futures = {exe.submit(extract_one, uid, audio_dir): uid
                       for uid in pending}
            for fut in tqdm(as_completed(futures), total=len(pending),
                            desc=f"  Extrayendo {audio_dir.parent.name}"):
                batch.append(fut.result())
                if len(batch) >= 100:
                    batch = _flush(batch, results)
    else:
        # Procesamiento secuencial (más fácil de depurar en MPS/Mac)
        for uid in tqdm(pending, desc=f"  Extrayendo {audio_dir.parent.name}"):
            batch.append(extract_one(uid, audio_dir))
            if len(batch) >= 100:
                batch = _flush(batch, results)

    if batch:
        _flush(batch, results)

    # ── DataFrame final ───────────────────────────────────────────────────
    feat_df = pd.DataFrame(results)

    # Unir con metadatos (label, transcripcion)
    meta_cols = ["id"] + [c for c in ["label","label_id","transcripcion"]
                           if c in df.columns]
    df["id"]  = df["id"].astype(str)
    feat_df["id"] = feat_df["id"].astype(str)
    feat_df = feat_df.merge(df[meta_cols], on="id", how="left")

    # Errores
    errors = feat_df[feat_df["error"] == True]
    if len(errors):
        print(f"\n  ⚠  {len(errors)} audios con error:")
        print(errors[["id","error_msg"]].to_string(index=False))

    feat_df = feat_df[feat_df["error"] == False].drop(
        columns=["error","error_msg"], errors="ignore")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    feat_df.to_parquet(out_path, index=False)
    checkpoint.unlink(missing_ok=True)   # limpiar checkpoint

    print(f"\n  ✓ Features guardadas: {out_path}  ({len(feat_df)} audios)")
    print(f"  Columnas: {list(feat_df.columns)}")
    return feat_df


# ──────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extrae features acústicos y guarda en parquet")
    parser.add_argument("--split", choices=["train","test","both"],
                        default="both")
    parser.add_argument("--workers", type=int, default=1,
                        help="Procesos paralelos (1=secuencial, recomendado en Mac)")
    args = parser.parse_args()

    try:
        import librosa
    except ImportError:
        raise ImportError("Instala: pip install librosa soundfile")

    _, test_df_raw = load_data()

    if args.split in ("train", "both"):
        train_df = _load_merged_train()
        extract_all(
            train_df, TRAIN_AUDIO,
            CACHE_DIR / "audio_features_train.parquet",
            n_workers=args.workers,
        )

    if args.split in ("test", "both"):
        _, test_df = load_data()
        extract_all(
            test_df, TEST_AUDIO,
            CACHE_DIR / "audio_features_test.parquet",
            n_workers=args.workers,
        )
