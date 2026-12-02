"""Wczytywanie, czyszczenie i pobieranie obrazów zbioru MM-Food-100K (etykieta: nazwa dania)."""

from __future__ import annotations

import hashlib
import io
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

from . import config

# ----------------------------------------------------------------------------
# Normalizacja nazw dań
# ----------------------------------------------------------------------------


def normalize_text(s) -> str:
    """Małe litery, bez nawiasów i znaków specjalnych, pojedyncze spacje."""
    s = str(s).lower().strip()
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"[^\w\s-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# ----------------------------------------------------------------------------
# Wczytanie i przygotowanie tabeli
# ----------------------------------------------------------------------------


def load_raw() -> pd.DataFrame:
    """Pobiera tabelę (bez obrazów, tylko URL-e) z Hugging Face Hub."""
    from datasets import load_dataset

    ds = load_dataset(config.HF_DATASET, split="train")
    return ds.to_pandas()


def build_table(
    raw: pd.DataFrame,
    top_dishes: int | None = None,
    min_per_class: int = 5,
    max_per_class: int | None = None,
    min_food_prob: float = 0.5,
    camera_only: bool = False,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Czyszczenie i normalizacja nazw dań; zwraca tabelę (image_url, dish)."""
    df = raw.copy()
    df = df.dropna(subset=["image_url", "dish_name"]).drop_duplicates("image_url")

    if "food_prob" in df.columns:
        df = df[df["food_prob"].fillna(0) >= min_food_prob]
    if camera_only and {"camera_or_phone_prob", "online_download_prob"} <= set(
        df.columns
    ):
        df = df[df["camera_or_phone_prob"] >= df["online_download_prob"]]

    df["dish"] = df["dish_name"].map(normalize_text)
    df = df[df["dish"] != ""]

    # Dania: domyślnie WSZYSTKIE, które mają co najmniej `min_per_class` zdjęć (walidacja krzyżowa k-krotna
    # wymaga co najmniej k zdjęć na danie). `top_dishes` (None = bez limitu) ogranicza liczbę klas.
    counts = df["dish"].value_counts()
    keep = counts[counts >= min_per_class].index
    if top_dishes:
        keep = keep[:top_dishes]
    df = df[df["dish"].isin(keep)]

    # Opcjonalne ograniczenie liczby próbek na klasę (None = bez limitu).
    df = df.sample(frac=1.0, random_state=seed)
    if max_per_class:
        df = df.groupby("dish", group_keys=False).head(max_per_class)

    return df[["image_url", "dish"]].reset_index(drop=True)


# ----------------------------------------------------------------------------
# Pobieranie obrazów
# ----------------------------------------------------------------------------


def _image_path(url: str, out_dir: Path) -> Path:
    return out_dir / (hashlib.md5(url.encode("utf-8")).hexdigest() + ".jpg")


_tls = threading.local()
DEAD_LINKS_PATH = config.ARTIFACTS / "dead_links.txt"


def _session() -> requests.Session:
    """Jedna sesja HTTP na wątek: ponowne użycie połączeń (keep-alive) zamiast nowego połączenia dla każdego zdjęcia."""
    if not hasattr(_tls, "s"):
        s = requests.Session()
        s.headers["User-Agent"] = "Mozilla/5.0"
        ad = requests.adapters.HTTPAdapter(
            pool_connections=4, pool_maxsize=4, max_retries=0
        )
        s.mount("http://", ad)
        s.mount("https://", ad)
        _tls.s = s
    return _tls.s


def _download_one(args) -> str:
    """Zwraca: "ok" | "dead" (trwale niedostępny: HTTP 4xx lub uszkodzony obraz) | "err" (błąd przejściowy)."""
    url, path, max_side = args
    if path.exists():
        return "ok"
    try:
        r = _session().get(
            url, timeout=(4, 10)
        )  # (połączenie, odczyt): martwe hosty nie blokują wątku na 15 s
        if 400 <= r.status_code < 500:
            return "dead"
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content))
        img.draft(
            "RGB", (max_side, max_side)
        )  # JPEG: dekodowanie od razu w mniejszej skali (szybciej)
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side))
        tmp = path.with_suffix(".tmp")
        img.save(tmp, "JPEG", quality=90)
        tmp.replace(
            path
        )  # zapis atomowy: przerwane pobieranie nie zostawia uszkodzonego pliku
        return "ok"
    except (OSError, ValueError) as e:
        return "dead" if isinstance(e, Image.UnidentifiedImageError) else "err"
    except Exception:  # noqa: BLE001
        return "err"


def download_images(
    df: pd.DataFrame,
    out_dir: Path = config.IMAGES_DIR,
    max_side: int = 384,
    workers: int = 64,
) -> pd.DataFrame:
    """Pobiera obrazy lokalnie; zwraca tylko wiersze z poprawnie pobranym plikiem.

    Pobieranie jest ograniczone przez sieć, nie procesor, więc domyślnie używa wielu wątków (64).
    Adresy trwale niedostępne zapisują się w artifacts/dead_links.txt i są pomijane przy kolejnych uruchomieniach.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dead = (
        set(DEAD_LINKS_PATH.read_text().split()) if DEAD_LINKS_PATH.exists() else set()
    )
    paths = [_image_path(u, out_dir) for u in df["image_url"]]
    jobs = [
        (u, p, max_side)
        for u, p in zip(df["image_url"], paths)
        if p.exists() or u not in dead
    ]
    skipped = len(df) - len(jobs)
    if skipped:
        print(
            f"Pomijam {skipped} adresów oznaczonych wcześniej jako martwe ({DEAD_LINKS_PATH.name})."
        )
    results: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for (u, _, _), res in zip(
            jobs,
            tqdm(
                ex.map(_download_one, jobs), total=len(jobs), desc="Pobieranie obrazów"
            ),
        ):
            results[u] = res
    new_dead = {u for u, r in results.items() if r == "dead"}
    if new_dead:
        DEAD_LINKS_PATH.write_text("\n".join(sorted(dead | new_dead)))
    ok = np.array(
        [results.get(u) == "ok" or p.exists() for u, p in zip(df["image_url"], paths)]
    )
    df = df.copy()
    df["image_path"] = [str(p) for p in paths]
    print(
        f"Pobrano {int(ok.sum())} / {len(df)} obrazów (martwe linki: {len(df) - int(ok.sum())})."
    )
    return df[ok].reset_index(drop=True)


def drop_rare_dishes(df: pd.DataFrame, min_per_class: int) -> pd.DataFrame:
    """Usuwa dania, które po pobraniu obrazów (martwe linki) mają mniej niż `min_per_class` zdjęć."""
    counts = df["dish"].map(df["dish"].value_counts())
    return df[counts >= min_per_class].reset_index(drop=True)


# ----------------------------------------------------------------------------
# Filtrowanie klas po pobraniu
# ----------------------------------------------------------------------------


# ----------------------------------------------------------------------------
# Obrazy -> tablice uint8 (cache w pamięci/dysku)
# ----------------------------------------------------------------------------


def to_array(img, size: int = config.IMG_SIZE) -> np.ndarray:
    """Ścieżka lub PIL.Image -> tablica uint8 (size, size, 3): skalowanie krótszego boku + kadr środkowy."""
    if not isinstance(img, Image.Image):
        img = Image.open(img)
    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return np.asarray(img.crop((left, top, left + size, top + size)), dtype=np.uint8)


def load_or_build_array(paths: list[str], size: int = config.IMG_SIZE) -> np.ndarray:
    """Zwraca tablicę (N, size, size, 3) uint8; liczy ją raz i zapisuje w artifacts/."""
    f = config.ARTIFACTS / f"images_{size}.npz"
    key = hashlib.md5("\n".join(paths).encode("utf-8")).hexdigest()
    if f.exists():
        d = np.load(f)
        if str(d["key"]) == key:
            return d["images"]
    with ThreadPoolExecutor(max_workers=8) as ex:
        arr = np.stack(
            list(
                tqdm(
                    ex.map(lambda p: to_array(p, size), paths),
                    total=len(paths),
                    desc="Przygotowanie tablicy obrazów",
                )
            )
        )
    np.savez_compressed(f, images=arr, key=key)
    return arr


# ----------------------------------------------------------------------------
# Pomocnicze funkcje dla etapów modelowania
# ----------------------------------------------------------------------------


class IndexedArray:
    """Widok na wybrane wiersze dużej tablicy obrazów bez kopiowania jej (oszczędza RAM przy walidacji krzyżowej)."""

    def __init__(self, base: np.ndarray, idx):
        self.base = base
        self.idx = np.asarray(idx)

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, key):
        return self.base[self.idx[key]]

    @property
    def shape(self):
        return (len(self.idx),) + tuple(self.base.shape[1:])


def load_metadata() -> pd.DataFrame:
    if not config.METADATA_PATH.exists():
        raise FileNotFoundError(
            "Brak metadata.parquet. Uruchom najpierw scripts/01_prepare_data.py"
        )
    return pd.read_parquet(config.METADATA_PATH)
