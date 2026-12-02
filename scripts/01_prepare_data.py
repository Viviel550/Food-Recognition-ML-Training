"""Etap 1: pobranie MM-Food-100K z Hugging Face, czyszczenie nazw dań, pobranie obrazów.

Przykład:
    python scripts/01_prepare_data.py                    # wszystkie dania (min. 5 zdjęć)
    python scripts/01_prepare_data.py --top-dishes 100   # tylko 100 najczęstszych
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from foodrec import config, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--top-dishes",
        type=int,
        default=None,
        help="liczba najczęstszych dań (domyślnie: wszystkie)",
    )
    ap.add_argument(
        "--min-per-class",
        type=int,
        default=5,
        help="min. zdjęć na danie; musi być >= liczby foldów walidacji krzyżowej (domyślnie 5)",
    )
    ap.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="maks. zdjęć na danie (domyślnie: bez limitu)",
    )
    ap.add_argument("--min-food-prob", type=float, default=0.5)
    ap.add_argument(
        "--camera-only",
        action="store_true",
        help="tylko zdjęcia zrobione aparatem (camera_or_phone_prob >= online_download_prob)",
    )
    ap.add_argument(
        "--max-side",
        type=int,
        default=384,
        help="maks. dłuższy bok zapisywanego obrazu",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=64,
        help="liczba wątków pobierania (praca sieciowa, więc może być duża)",
    )
    args = ap.parse_args()

    config.ensure_dirs()
    print("Wczytywanie danych z Hugging Face...")
    raw = data.load_raw()
    print(f"Surowa tabela: {len(raw)} wierszy, kolumny: {list(raw.columns)}")

    df = data.build_table(
        raw,
        top_dishes=args.top_dishes,
        min_per_class=args.min_per_class,
        max_per_class=args.max_per_class,
        min_food_prob=args.min_food_prob,
        camera_only=args.camera_only,
    )
    print(f"Po czyszczeniu: {len(df)} wierszy, {df['dish'].nunique()} dań")

    df = data.download_images(df, max_side=args.max_side, workers=args.workers)
    df = data.drop_rare_dishes(df, args.min_per_class)  # po usunięciu martwych linków
    df.to_parquet(config.METADATA_PATH, index=False)

    print(f"Zapisano {config.METADATA_PATH}")
    print(f"Obrazów: {len(df)}, dań: {df['dish'].nunique()}")
    print("Przykładowe dania:", ", ".join(df["dish"].value_counts().index[:10]))


if __name__ == "__main__":
    main()
