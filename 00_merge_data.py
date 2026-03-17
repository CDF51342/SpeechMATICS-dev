"""
00_merge_data.py — Fusiona train + trial en un único dataset.

Estructura esperada:
    data/train/corpus_ironia_iberlef2026_train.csv   (id, transcripcion, label)
    data/train/audios/<id>.flac
    data/trial/corpus_ironia_iberlef2026_trial.csv   (id, transcripcion, label)
    data/trial/audios/<id>.flac

Resultado:
    data/train/corpus_merged.csv     ← CSV unificado (usado por todos los scripts)
    data/train/audios/<id>.flac      ← audios de trial nuevos copiados aquí

El resto de scripts deben usar TRAIN_CSV = "data/train/corpus_merged.csv"
Ejecutar UNA VEZ antes de cualquier otro script.

Uso:
    python 00_merge_data.py
    python 00_merge_data.py --dry-run   # solo muestra qué haría, sin copiar
"""
import argparse, shutil
import pandas as pd
from pathlib import Path

TRAIN_CSV   = Path("data/train/corpus_ironia_iberlef2026_train.csv")
TRIAL_CSV   = Path("data/trial/train/trial_train.csv")
TRAIN_AUDIO = Path("data/train/audios")
TRIAL_AUDIO = Path("data/trial/train/audios")
MERGED_CSV  = Path("data/train/corpus_merged.csv")


def merge(dry_run: bool = False):
    # ── Cargar train ──────────────────────────────────────────────────────
    if not TRAIN_CSV.exists():
        raise FileNotFoundError(f"No encontrado: {TRAIN_CSV}")
    train_df = pd.read_csv(TRAIN_CSV)
    print(f"Train original : {len(train_df)} muestras")

    # ── Cargar trial (si existe) ──────────────────────────────────────────
    if not TRIAL_CSV.exists():
        print(f"⚠  No se encontró trial CSV ({TRIAL_CSV}). Usando solo train.")
        if not MERGED_CSV.exists():
            shutil.copy(TRAIN_CSV, MERGED_CSV)
            print(f"✓ Copiado train → {MERGED_CSV}")
        return

    trial_df = pd.read_csv(TRIAL_CSV)
    print(f"Trial original : {len(trial_df)} muestras")

    # ── Detectar IDs nuevos en trial ──────────────────────────────────────
    train_ids = set(train_df["id"].astype(str))
    trial_df["id"] = trial_df["id"].astype(str)
    nuevos = trial_df[~trial_df["id"].isin(train_ids)]
    duplicados = trial_df[trial_df["id"].isin(train_ids)]

    print(f"\nIDs en trial que YA existen en train : {len(duplicados)}")
    print(f"IDs en trial NUEVOS (no en train)    : {len(nuevos)}")

    if len(nuevos) == 0:
        print("\n✓ No hay datos nuevos en trial. Se mantiene train original.")
        if not MERGED_CSV.exists():
            shutil.copy(TRAIN_CSV, MERGED_CSV)
            print(f"  Copiado train → {MERGED_CSV}")
        return

    # ── Mostrar resumen de nuevos ─────────────────────────────────────────
    print(f"\nNuevos ejemplos por clase:")
    print(nuevos["label"].value_counts().to_string())
    print(f"\nPrimeros 5 nuevos:")
    print(nuevos[["id","label","transcripcion"]].head().to_string(index=False))

    if dry_run:
        print("\n[DRY RUN] No se ha modificado nada.")
        return

    # ── Copiar audios nuevos a data/train/audios/ ─────────────────────────
    TRAIN_AUDIO.mkdir(parents=True, exist_ok=True)
    copiados, no_encontrados = 0, 0

    for uid in nuevos["id"]:
        src = TRIAL_AUDIO / f"{uid}.flac"
        dst = TRAIN_AUDIO / f"{uid}.flac"
        if dst.exists():
            continue   # ya está (ejecución anterior)
        if src.exists():
            shutil.copy2(src, dst)
            copiados += 1
        else:
            print(f"  ⚠  Audio no encontrado: {src}")
            no_encontrados += 1

    print(f"\nAudios copiados     : {copiados}")
    print(f"Audios no encontrados: {no_encontrados}")

    # ── Construir CSV merged ──────────────────────────────────────────────
    # Aseguramos que las columnas coinciden antes de concatenar
    cols = ["id", "transcripcion", "label"]
    merged_df = pd.concat(
        [train_df[cols], nuevos[cols]],
        ignore_index=True
    ).drop_duplicates(subset="id")

    merged_df.to_csv(MERGED_CSV, index=False)

    print(f"\n{'='*55}")
    print(f"  CSV merged guardado: {MERGED_CSV}")
    print(f"  Total muestras     : {len(merged_df)}")
    print(f"  Distribución clases:")
    print(merged_df["label"].value_counts().to_string())
    print(f"{'='*55}")

    # ── Verificar audios ──────────────────────────────────────────────────
    missing_audio = []
    for uid in merged_df["id"].astype(str):
        if not (TRAIN_AUDIO / f"{uid}.flac").exists():
            missing_audio.append(uid)
    if missing_audio:
        print(f"\n⚠  {len(missing_audio)} audios del CSV merged no tienen .flac:")
        for uid in missing_audio[:10]:
            print(f"   {uid}")
    else:
        print(f"\n✓ Todos los {len(merged_df)} audios están presentes en {TRAIN_AUDIO}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fusiona train + trial")
    parser.add_argument("--dry-run", action="store_true",
                        help="Solo muestra qué haría, sin copiar ni escribir")
    args = parser.parse_args()
    merge(dry_run=args.dry_run)
