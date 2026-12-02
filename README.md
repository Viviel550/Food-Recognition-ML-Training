# Dokumentacja projektu: rozpoznawanie dań ze zdjęć

**Zbiór danych:** [MM-Food-100K](https://huggingface.co/datasets/Humanbased-AI/MM-Food-100K) (Hugging Face)
**Język / środowisko:** Python, PyTorch, scikit-learn, matplotlib
**Kontekst:** projekt z przedmiotu *Uczenie Maszyn*, ścieżka aplikacyjna (implementacja prototypu systemu)

---

## Spis treści

1. [Opis projektu](#1-opis-projektu)
2. [Metody nauczania wykorzystane w modelu](#2-metody-nauczania-wykorzystane-w-modelu)
3. [Struktura projektu (drzewo plików)](#3-struktura-projektu-drzewo-plików)
4. [Przepływ danych](#4-przepływ-danych)
5. [Dane](#5-dane)
6. [Opis modułów i skryptów](#6-opis-modułów-i-skryptów)
7. [Wymagania i instalacja](#7-wymagania-i-instalacja)
8. [Uruchomienie krok po kroku](#8-uruchomienie-krok-po-kroku)
9. [Parametry konfiguracyjne](#9-parametry-konfiguracyjne)
10. [Wyniki i metryki](#10-wyniki-i-metryki)
11. [Użycie programistyczne (API)](#11-użycie-programistyczne-api)
12. [Zgodność z wytycznymi przedmiotu](#12-zgodność-z-wytycznymi-przedmiotu)
13. [Ograniczenia i znane problemy](#13-ograniczenia-i-znane-problemy)
14. [Rozwiązywanie problemów](#14-rozwiązywanie-problemów)
15. [Możliwe rozszerzenia](#15-możliwe-rozszerzenia)
16. [Bibliografia](#16-bibliografia)

---

## 1. Opis projektu

System na podstawie **jednego zdjęcia posiłku** zwraca **trzy najbardziej prawdopodobne dania** wraz z prawdopodobieństwami, np. `pho (0.41)`, `noodle soup (0.22)`, `beef noodle (0.09)`.

Model jest **własną siecią konwolucyjną trenowaną od zera**. Nie korzysta z żadnych pretrenowanych wag ani modeli. Z Hugging Face pobierany jest wyłącznie zbiór danych.

Projekt składa się z trzech etapów uruchamianych osobnymi skryptami: przygotowanie danych, trening z oceną (walidacja krzyżowa), prototyp aplikacji.

---

## 2. Metody nauczania wykorzystane w modelu

### 2.1. Podsumowanie

Zadanie jest realizowane jako **nadzorowana klasyfikacja wieloklasowa** (*supervised multiclass classification*): każde zdjęcie ma dokładnie jedno poprawne danie spośród *N* klas. Całość to jedna sieć konwolucyjna uczona od zera, oceniana **k-krotną walidacją krzyżową**.

| Element | Metoda |
|---|---|
| Zadanie | klasyfikacja jednoetykietowa wieloklasowa (*multiclass classification*) |
| Model | sieć konwolucyjna typu ResNet, trenowana od zera |
| Wyjście | funkcja *softmax*: prawdopodobieństwa dań sumujące się do 1 |
| Strata | entropia krzyżowa (*categorical cross-entropy*) z wygładzaniem etykiet (*label smoothing*) |
| Optymalizacja | AdamW z harmonogramem One-Cycle, augmentacja danych, wczesne zatrzymanie |
| Ocena | stratyfikowana walidacja krzyżowa (k = 5 domyślnie) |

### 2.2. Klasyfikacja wieloklasowa: softmax, entropia krzyżowa, wygładzanie etykiet

- **Softmax:** głowica liniowa zwraca po jednym wyniku na danie, a funkcja *softmax* zamienia je w prawdopodobieństwa sumujące się do 1. Predykcją jest danie o największym prawdopodobieństwie, a w aplikacji pokazywane są trzy najlepsze (*top-3*).
- **Entropia krzyżowa:** miara błędu. Karze niskie prawdopodobieństwo przypisane prawdziwemu daniu.
- **Wygładzanie etykiet** (*label smoothing*, współczynnik 0,1): prawdziwa klasa dostaje cel ok. 0,9 zamiast 1,0, co zmniejsza nadmierną pewność modelu i ogranicza przeuczenie. Wygładzanie jest stosowane tylko w trakcie uczenia, a nie przy liczeniu straty walidacyjnej.

### 2.3. Architektura sieci

Sieć `FoodNet` (plik `foodrec/foodnet.py`) to niewielka sieć rezydualna w stylu ResNet, inicjalizowana losowo:

```
Wejście: obraz 3 × 128 × 128, wartości w [-1, 1]
 │
 ├─ Warstwa wejściowa: Conv 3×3 (krok 2) → BatchNorm → ReLU                 [w filtrów]
 ├─ Etap 1: 2 × ResBlock                                                   [w   filtrów]
 ├─ Etap 2: 2 × ResBlock (pierwszy z krokiem 2)                            [2w  filtrów]
 ├─ Etap 3: 2 × ResBlock (pierwszy z krokiem 2)                            [4w  filtrów]
 ├─ Etap 4: 2 × ResBlock (pierwszy z krokiem 2)                            [8w  filtrów]
 ├─ Global Average Pooling  → wektor o długości 8w
 ├─ Warstwa wspólna: Linear(8w → 8w) → ReLU → Dropout(0,3)
 └─ Głowica „danie": Linear(8w → liczba_dań)
```

Domyślnie `w = 32`, więc liczba filtrów wynosi kolejno 32, 64, 128 i 256.

| Element | Rola |
|---|---|
| **Konwolucja** | wykrywa wzorce w obrazie (krawędzie → tekstury → kształty) |
| **Normalizacja wsadowa** | stabilizuje i przyspiesza uczenie |
| **ReLU** | nieliniowość |
| **Blok rezydualny** (*ResBlock*) | dwie konwolucje 3×3 oraz połączenie skrótowe (suma wejścia i wyjścia), co ułatwia przepływ gradientu |
| **Global Average Pooling** | uśrednia każdy filtr po całym obrazie i daje jeden wektor opisujący zdjęcie |
| **Dropout** | losowo wyłącza 30% neuronów w trakcie uczenia, co ogranicza przeuczenie |

### 2.4. Procedura uczenia

| Element | Opis |
|---|---|
| **Propagacja wsteczna** na mini-wsadach | gradient straty liczony dla 64 obrazów naraz; tylko bieżący wsad trafia na GPU |
| **Optymalizator AdamW** | adaptacyjny krok dla każdej wagi oraz rozdzielony zanik wag (*weight decay* = 0,05) |
| **Harmonogram One-Cycle** | współczynnik uczenia rośnie do wartości szczytowej (`lr` = 2·10⁻³), a potem maleje niemal do zera |
| **Augmentacja danych** | losowo w każdym wsadzie (na GPU): skala 0,7–1,0, obrót ±0,17 rad (≈ ±10°), przesunięcie, odbicie poziome, zmiana kontrastu (0,8–1,2) i jasności (±0,15) |
| **Wczesne zatrzymanie** | jeśli strata walidacyjna nie poprawia się przez 6 epok z rzędu, uczenie się kończy, a przywracane są wagi z najlepszej epoki |
| **Mieszana precyzja** (*AMP*) | liczby 16-bitowe tam, gdzie to bezpieczne (tylko na GPU) |

Domyślnie uczenie trwa maksymalnie **30 epok** (epoka = jedno przejście po całym zbiorze uczącym). Ponieważ harmonogram One-Cycle jest planowany na pełną liczbę epok, wcześniejsze zatrzymanie przerywa go, zanim współczynnik uczenia zdąży w pełni zmaleć, co jest zachowaniem normalnym.

### 2.5. Walidacja krzyżowa i model końcowy

- **Walidacja krzyżowa k-krotna** (domyślnie k = 5, `--folds`), **stratyfikowana względem dania** (`StratifiedKFold`: każde danie ma podobny udział w każdym foldzie).
- **Każda runda** buduje sieć **od nowa** (losowe wagi), uczy ją na k−1 foldach i ocenia na pozostałym foldzie, którego sieć nie widziała. Dzięki temu każde zdjęcie jest raz zdjęciem testowym.
- **Mały zbiór walidacyjny w rundzie:** z części uczącej każdej rundy wydzielane jest 10% (`--val-frac`, też stratyfikowane) do wczesnego zatrzymania i wyboru najlepszej epoki. Zbiór ten nie wpływa na wagi, ale wpływa na decyzje o zatrzymaniu. Fold testowy nie bierze udziału w żadnej decyzji.
- **Wynik** to średnia ± odchylenie standardowe metryk z k rund (`cv_report.json`).
- **Model końcowy (zapisywany do prototypu)** jest uczony na **wszystkich** zdjęciach, z liczbą epok równą medianie najlepszych epok z rund. Nie ma wtedy osobnego zbioru do wczesnego zatrzymania, dlatego liczba epok pochodzi z walidacji krzyżowej. Jakość modelu końcowego szacuje średnia z rund, bo jego samego nie da się uczciwie ocenić na danych, na których się uczył.
- **Koszt:** uczenie trwa ok. k + 1 razy dłużej niż pojedynczy trening (k rund + model końcowy).
- Metryki są opisane w [rozdziale 10](#10-wyniki-i-metryki).

---

## 3. Struktura projektu (drzewo plików)

```
food_recognition/
├── README.md                     # ta dokumentacja
├── requirements.txt              # zależności Pythona
│
├── foodrec/                      # pakiet z logiką (moduły wielokrotnego użytku)
│   ├── __init__.py
│   ├── config.py                 # stałe: ścieżki, rozmiar obrazu, ziarno losowości
│   ├── data.py                   # wczytanie zbioru, czyszczenie nazw dań, pobieranie obrazów, tablice obrazów
│   ├── foodnet.py                # sieć ResNet (od zera) + FoodNetEstimator (API scikit-learn)
│   ├── evaluation.py             # metryki (scikit-learn) i wykresy (matplotlib)
│   └── pipeline.py               # FoodRecognizer: zdjęcie → trzy najbardziej prawdopodobne dania
│
├── scripts/                      # skrypty uruchamiane z linii poleceń (kolejność = numer)
│   ├── 01_prepare_data.py        # etap 1: dane z HF → metadata.parquet + obrazy
│   ├── 02_train.py               # etap 2: walidacja krzyżowa, model końcowy na wszystkich danych, wykresy
│   └── 03_app.py                 # etap 3: prototyp (Gradio) lub predykcja z CLI
│
└── artifacts/                    # TWORZONY AUTOMATYCZNIE podczas uruchamiania (nie ma go w repozytorium)
    ├── metadata.parquet          # oczyszczona tabela: dania i ścieżki obrazów
    ├── images/                   # pobrane obrazy (nazwa = skrót MD5 adresu URL, format JPEG)
    ├── dead_links.txt            # adresy trwale niedostępne (pomijane przy kolejnych uruchomieniach)
    ├── images_128.npz            # cache obrazów jako tablica uint8 (N × 128 × 128 × 3)
    ├── food_recognizer.joblib    # zapisany, gotowy system (sieć + nazwy dań)
    └── results/
        ├── cv_report.json              # metryki z każdej rundy, średnia ± odch. std., parametry modelu końcowego
        ├── training_curves_fold<k>.png # krzywe uczenia w k-tej rundzie
        ├── training_curves_final.png   # krzywa uczenia modelu końcowego (wszystkie dane)
        └── cv_confusion_dishes.png     # macierz pomyłek (predykcje out-of-fold), 20 najczęstszych dań
```

---

## 4. Przepływ danych

```
Hugging Face (MM-Food-100K)
        │  data.load_raw()
        ▼
   surowa tabela (image_url, dish_name, food_prob, …)
        │  data.build_table()       ← filtrowanie, normalizacja nazw dań, wybór dań
        ▼
   oczyszczona tabela (image_url, dish)
        │  data.download_images()   ← pobranie obrazów (martwe linki pomijane)
        │  data.drop_rare_dishes()  ← usunięcie dań z < min-per-class zdjęć po pobraniu
        ▼
   artifacts/metadata.parquet + artifacts/images/          (skrypt 01)
        │  data.load_or_build_array()   ← obrazy → tablica uint8 (cache .npz)
        ▼
k × FoodNetEstimator.fit(fold uczący, eval_set=mała walidacja) + ocena na foldzie testowym
        │  + FoodNetEstimator.fit(wszystkie dane)  → model końcowy   (skrypt 02)
        │  + raport JSON, wykresy
        ▼
   artifacts/food_recognizer.joblib, artifacts/results/*
        │  FoodRecognizer.predict()
        ▼
   prototyp: Gradio / CLI                                  (skrypt 03)
```

---

## 5. Dane

### 5.1. Zbiór MM-Food-100K

Zbiór zawiera ok. 100 tys. wierszy i **tylko podział `train`** (brak oficjalnego podziału walidacyjnego i testowego). Obrazy nie są częścią zbioru, są dostępne pod adresami URL w kolumnie `image_url`.

| Kolumna | Opis | Użycie w projekcie |
|---|---|---|
| `image_url` | link do obrazu | pobieranie obrazów |
| `dish_name` | nazwa dania | etykieta klasyfikacji (po normalizacji) |
| `food_prob` | prawdopodobieństwo, że obraz zawiera jedzenie | filtrowanie |
| `camera_or_phone_prob`, `online_download_prob` | źródło zdjęcia | opcjonalne filtrowanie (`--camera-only`) |
| pozostałe kolumny (`ingredients`, `portion_size`, `nutritional_profile`, `food_type`, `cooking_method`, …) | | **nieużywane** |

### 5.2. Przygotowanie danych (`data.build_table`)

Kroki wykonywane w tej kolejności:

1. Usunięcie wierszy bez `image_url` lub `dish_name` oraz duplikatów adresów URL.
2. Filtr `food_prob ≥ --min-food-prob` (domyślnie 0,5).
3. Opcjonalnie (`--camera-only`): tylko zdjęcia, dla których `camera_or_phone_prob ≥ online_download_prob`.
4. Normalizacja nazwy dania: małe litery, usunięcie nawiasów i znaków specjalnych, ujednolicenie spacji. Powtarzające się nazwy łączą się w jedną klasę.
5. Wybór dań: domyślnie zostają **wszystkie** dania mające co najmniej `--min-per-class` (5) przykładów. `--top-dishes` opcjonalnie ogranicza liczbę klas.
6. Opcjonalne ograniczenie liczby przykładów na danie do `--max-per-class` (losowe, z ustalonym ziarnem). Domyślnie bez limitu.

Następnie `download_images` pobiera obrazy (wielowątkowo, z ponownym użyciem połączeń HTTP i krótkimi limitami czasu: 4 s na połączenie, 10 s na odczyt), skaluje do maks. `--max-side` pikseli i zapisuje jako JPEG. Wiersze z niedostępnym obrazem są usuwane. Adresy trwale niedostępne (HTTP 4xx, uszkodzony obraz) zapisują się w `artifacts/dead_links.txt` i są pomijane przy kolejnych uruchomieniach. Na końcu `drop_rare_dishes` usuwa dania, którym po usunięciu martwych linków zostało mniej niż `--min-per-class` zdjęć. Podziału na zbiory nie wykonuje się w etapie 1: robi to walidacja krzyżowa w `02_train.py`, która wymaga co najmniej k zdjęć na danie, więc `--min-per-class` musi być ≥ liczby foldów.

### 5.3. Przygotowanie obrazów dla sieci (`data.to_array`)

Skalowanie krótszego boku do `--img-size` px (domyślnie 128, interpolacja bikubiczna), kadr środkowy do kwadratu, zapis jako `uint8`. Przed podaniem do sieci wartości są skalowane do przedziału [-1, 1].

---

## 6. Opis modułów i skryptów

### 6.1. Pakiet `foodrec`

#### `config.py`
Stałe i ścieżki: `HF_DATASET`, `IMG_SIZE` (128), `SEED` (42), ścieżki do `artifacts/`. Funkcja `ensure_dirs()` tworzy potrzebne katalogi.

#### `data.py`

| Funkcja / klasa | Opis |
|---|---|
| `load_raw()` | pobiera tabelę (bez obrazów) z Hugging Face |
| `normalize_text(s)` | normalizacja nazwy dania |
| `build_table(raw, …)` | czyszczenie i wybór dań (patrz 5.2), zwraca tabelę `image_url`, `dish` |
| `download_images(df, …)` | wielowątkowe pobieranie obrazów, zwraca tylko wiersze z poprawnym plikiem |
| `drop_rare_dishes(df, n)` | usuwa dania z mniej niż `n` zdjęciami po pobraniu obrazów |
| `to_array(img, size)` | ścieżka lub obraz PIL → tablica `uint8` |
| `load_or_build_array(paths, size)` | tablica wszystkich obrazów z cache `images_<size>.npz` |
| `IndexedArray(X, idx)` | widok na wybrane wiersze tablicy obrazów bez kopiowania (foldy walidacji krzyżowej) |
| `load_metadata()` | wczytanie `metadata.parquet` |

#### `foodnet.py`
- `ResBlock`, `FoodNet`: architektura sieci (patrz 2.3).
- `augment(x)`: augmentacja wsadowa na tensorach (na GPU).
- `FoodNetEstimator`: estymator zgodny ze scikit-learn (`BaseEstimator`). Metody: `fit(X, y, eval_set=None)`, `predict_proba(X)`, `predict(X)`. Po uczeniu dostępne są atrybuty `history_` (strata i dokładność w epokach) oraz `best_epoch_`.

#### `evaluation.py`
`dish_metrics` oraz wykresy `plot_history` i `plot_confusion` (matplotlib).

#### `pipeline.py`
`FoodRecognizer`: łączy estymator z nazwami dań i przetwarzaniem obrazów. Metody: `predict(images, top_k=3)`, `save(path)`, `load(path)`.

### 6.2. Skrypty

| Skrypt | Zadanie | Wejście | Wyjście |
|---|---|---|---|
| `01_prepare_data.py` | pobranie i oczyszczenie danych, pobranie obrazów | internet | `metadata.parquet`, `images/` |
| `02_train.py` | walidacja krzyżowa, model końcowy na wszystkich danych, wykresy | `metadata.parquet`, `images/` | `food_recognizer.joblib`, `results/*` |
| `03_app.py` | prototyp: aplikacja Gradio lub predykcja z CLI | `food_recognizer.joblib` | interfejs w przeglądarce / JSON |

---

## 7. Wymagania i instalacja

### 7.1. Wymagania

- **Python** 3.9 lub nowszy.
- **Pakiety** (plik `requirements.txt`): `numpy`, `pandas`, `pyarrow`, `scikit-learn`, `matplotlib`, `datasets`, `requests`, `pillow`, `tqdm`, `joblib`, `torch`, `gradio`.
- **Zalecane minimalne wersje:** `scikit-learn ≥ 1.3`, `torch ≥ 2.3` (kod używa `torch.amp.GradScaler("cuda", …)`), `gradio ≥ 5.0` (kod używa argumentu `flagging_mode`).
- **Połączenie z internetem** podczas etapu 1 (zbiór z Hugging Face i obrazy z serwerów zewnętrznych).
- **Pamięć RAM:** tablica obrazów zajmuje ok. 49 KB na obraz przy 128×128 (ok. 3,7 GB dla 75 tys. zdjęć), a przy 160×160 ok. 77 KB na obraz. Przy tworzeniu tablicy zużycie chwilowo się podwaja.
- **Miejsce na dysku:** obrazy (do 384 px dłuższego boku) zajmują zwykle od kilku do kilkunastu GB dla pełnego zbioru.
- **Karta graficzna:** zalecana (NVIDIA CUDA lub AMD ROCm). Bez niej trening działa na CPU, ale jest znacznie wolniejszy.

### 7.2. Instalacja

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Dla treningu na GPU najpierw zainstaluj wersję PyTorch z CUDA (lub ROCm) według instrukcji na stronie pytorch.org, a dopiero potem wykonaj `pip install -r requirements.txt`. W przeciwnym razie `pip` zainstaluje wersję CPU.

---

## 8. Uruchomienie krok po kroku

Wszystkie polecenia uruchamiaj z głównego katalogu projektu.

### 8.1. Szybki test całego przepływu

```bash
python scripts/01_prepare_data.py --top-dishes 20 --max-per-class 100
python scripts/02_train.py --epochs 2 --width 16 --img-size 64 --folds 3
python scripts/03_app.py
```

Służy wyłącznie do sprawdzenia, czy wszystko działa i ile trwa jedna epoka. Wyniki tak uczonego modelu nie mają wartości merytorycznej.

### 8.2. Pełny przebieg

```bash
python scripts/01_prepare_data.py
python scripts/02_train.py
python scripts/03_app.py
```

Etap 1 można powtarzać: już pobrane obrazy są pomijane. Cache obrazów w etapie 2 jest ważny tylko dla tej samej listy plików, a przy zmianie danych jest liczony od nowa.

### 8.3. Predykcja z linii poleceń

```bash
python scripts/03_app.py --image sciezka/do/zdjecia.jpg
```

Wynik jest wypisywany jako JSON (patrz [rozdział 11](#11-użycie-programistyczne-api)).

### 8.4. Trening na słabym sprzęcie (CPU) lub w Google Colab

```bash
python scripts/01_prepare_data.py --top-dishes 30 --max-per-class 200
python scripts/02_train.py --img-size 64 --width 16 --epochs 20 --folds 3
```

Alternatywą jest uruchomienie tych samych skryptów w usłudze z darmowym GPU (Google Colab, Kaggle) i pobranie pliku `artifacts/food_recognizer.joblib`.

---

## 9. Parametry konfiguracyjne

### 9.1. `01_prepare_data.py`

| Parametr | Domyślnie | Znaczenie |
|---|---|---|
| `--top-dishes` | bez limitu | liczba najczęstszych dań (klas); domyślnie wszystkie |
| `--min-per-class` | 5 | minimalna liczba przykładów, aby danie weszło do puli (≥ liczby foldów) |
| `--max-per-class` | bez limitu | maksymalna liczba przykładów na danie |
| `--min-food-prob` | 0,5 | minimalne `food_prob` obrazu |
| `--camera-only` | wyłączone | tylko zdjęcia wykonane aparatem (wg prawdopodobieństw) |
| `--max-side` | 384 | maksymalny dłuższy bok zapisywanego obrazu (px) |
| `--workers` | 64 | liczba wątków pobierania (praca sieciowa, więc może być duża; przy błędach połączeń zmniejsz) |

### 9.2. `02_train.py`

| Parametr | Domyślnie | Znaczenie |
|---|---|---|
| `--img-size` | 128 | bok obrazu wejściowego (px). Mniej = szybciej, ale mniej szczegółów |
| `--width` | 32 | liczba filtrów w pierwszej warstwie (kolejne etapy: ×1, ×2, ×4, ×8) |
| `--epochs` | 30 | maksymalna liczba epok |
| `--batch-size` | 64 | liczba obrazów w jednej aktualizacji wag |
| `--lr` | 0,002 | szczytowy współczynnik uczenia |
| `--patience` | 6 | liczba epok bez poprawy walidacji przed zatrzymaniem |
| `--folds` | 5 | liczba foldów walidacji krzyżowej (k) |
| `--val-frac` | 0,1 | część zbioru uczącego rundy na wczesne zatrzymanie |
| `--no-final` | wyłączone | pomiń trening modelu końcowego na wszystkich danych (tylko walidacja krzyżowa) |
| `--seed` | 42 | ziarno losowości (powtarzalność) |

Parametry ustawiane w konstruktorze `FoodNetEstimator` (plik `foodnet.py`), bez flag w linii poleceń:

| Parametr | Domyślnie | Znaczenie |
|---|---|---|
| `weight_decay` | 0,05 | zanik wag w AdamW (regularyzacja) |
| `dropout` | 0,3 | odsetek wyłączanych neuronów w warstwie wspólnej |
| `label_smoothing` | 0,1 | wygładzanie etykiet dania |

### 9.3. `03_app.py`

| Parametr | Znaczenie |
|---|---|
| `--model` | ścieżka do pliku modelu (domyślnie `artifacts/food_recognizer.joblib`) |
| `--image` | ścieżka do zdjęcia, tryb CLI (bez uruchamiania interfejsu) |
| `--share` | publiczny link Gradio |

---

## 10. Wyniki i metryki

Po walidacji krzyżowej `02_train.py` wypisuje średnie ± odchylenia standardowe metryk i zapisuje je w `artifacts/results/cv_report.json`. Plik zawiera pola `per_fold` (lista z metrykami każdej rundy), `summary` (dla każdej metryki `mean` i `std`), `best_epochs`, `final_model` oraz `params`. Metryki pojedynczej rundy:

```json
{ "accuracy": …, "balanced_accuracy": …, "macro_f1": …, "weighted_f1": …,
  "top3_accuracy": …, "top5_accuracy": … }
```

### 10.1. Definicje metryk

| Metryka | Opis |
|---|---|
| `accuracy` | odsetek poprawnie rozpoznanych dań |
| `balanced_accuracy` | średnia czułość po klasach (odporna na niezbalansowanie) |
| `macro_f1` | F1 liczone osobno dla każdego dania i uśrednione (każde danie liczy się tak samo, także rzadkie) |
| `weighted_f1` | F1 uśrednione z wagami równymi liczebności klas |
| `top3_accuracy`, `top5_accuracy` | czy prawdziwe danie jest wśród 3 (5) najbardziej prawdopodobnych |

F1 to średnia harmoniczna precyzji (jaka część zdjęć uznanych za dane danie naprawdę nim jest) i czułości (jaka część zdjęć tego dania została znaleziona).

### 10.2. Wykresy

| Plik | Zawartość |
|---|---|
| `training_curves_fold<k>.png` | strata uczenia i walidacji oraz dokładność dania na walidacji w kolejnych epokach rundy k (pozwala ocenić przeuczenie) |
| `training_curves_final.png` | strata uczenia modelu końcowego na wszystkich danych |
| `cv_confusion_dishes.png` | znormalizowana macierz pomyłek dla 20 najczęstszych dań, z predykcji *out-of-fold* (każde zdjęcie oceniał model, który go nie widział) |

---

## 11. Użycie programistyczne (API)

### 11.1. Predykcja

```python
from foodrec import config
from foodrec.pipeline import FoodRecognizer

system = FoodRecognizer.load(config.MODEL_PATH)
result = system.predict(["zdjecie.jpg"], top_k=3)[0]   # także obiekty PIL.Image

print(result)
```

Format wyniku:

```python
{"dish": [("pho", 0.41), ("noodle soup", 0.22), ("beef noodle", 0.09)]}
```

Nazwy dań są po normalizacji (małe litery).

### 11.2. Użycie estymatora bezpośrednio

```python
from foodrec.foodnet import FoodNetEstimator

est = FoodNetEstimator(width=32, epochs=30)          # parametry jak w sklearn
est.fit(X_train, y_train, eval_set=(X_val, y_val))   # X: uint8 (N, H, W, 3), y: etykiety całkowite

proba = est.predict_proba(X_test)                    # (N, liczba_dań)
dishes = est.predict(X_test)                         # indeksy dań
```

Indeksy dań odpowiadają kolejności klas z `LabelEncoder` (zapisanej w `FoodRecognizer.dish_names`).

---

## 12. Zgodność z wytycznymi przedmiotu

| Wytyczna | Realizacja |
|---|---|
| Kod w języku Python | cały projekt |
| Zgodność z API i narzędziami scikit-learn | `FoodNetEstimator` dziedziczy po `BaseEstimator` (metody `fit`, `predict`, `predict_proba`, `get_params`); `LabelEncoder`, `StratifiedKFold`, `train_test_split` i wszystkie metryki pochodzą z scikit-learn |
| Wizualizacje w matplotlib | `evaluation.py` |
| Metody w osobnych modułach, unikanie ponownego definiowania istniejących elementów | logika w pakiecie `foodrec` (po jednym module na odpowiedzialność); gotowe elementy (metryki, walidacja krzyżowa, kodowanie etykiet, optymalizator, warstwy sieci) pochodzą z bibliotek |
| Kod eksperymentów w pojedynczych skryptach | `scripts/01…03` |
| Działający prototyp systemu | `03_app.py` (Gradio / CLI) |
| Model tworzony od zera | sieć inicjalizowana losowo, bez pretrenowanych wag |
| Raport LNCS/IEEE (max 10 stron) oraz deklaracja użycia narzędzi AI | poza zakresem tej dokumentacji. **Deklarację należy dodać do raportu** zgodnie z wytycznymi PWr |

Uwaga: sieć jest zaimplementowana w PyTorch i opakowana w estymator w stylu scikit-learn. Jeżeli prowadzący rozumie „model od zera" jako implementację samych algorytmów (np. w numpy), warto to uzgodnić.

---

## 13. Ograniczenia i znane problemy

- **Niespójne nazwy dań.** `dish_name` to tekst swobodny, a bardzo podobne dania mają różne nazwy („Noodle Soup", „Noodle Bowl", „Noodles in broth"), podczas gdy zdjęcia są niemal nieodróżnialne. Dokładność dania jest więc z natury ograniczona. Metryka *top-3* może wypaść wyraźnie lepiej.
- **Uczenie od zera** na ograniczonej liczbie zdjęć daje wyraźnie niższą jakość niż wykorzystanie sieci pretrenowanych. To oczekiwane i należy to opisać w raporcie.
- **Niezbalansowanie klas.** Domyślnie nie jest ograniczane (wszystkie dania, bez limitu na klasę). Wiele dań ma tylko kilka zdjęć, więc `macro_f1` będzie wyraźnie niższe niż `accuracy`. Można to zmniejszyć przez `--min-per-class`, `--max-per-class` i `--top-dishes`.
- **Duplikaty obrazów.** Usuwane są tylko powtórzone adresy URL. To samo zdjęcie pod różnymi adresami może trafić jednocześnie do części uczącej i testowej i zawyżyć wyniki.
- **Dostępność obrazów.** Linki mogą być nieaktywne (są pomijane z komunikatem o liczbie martwych linków). Liczba pozostałych przykładów może być mniejsza od założonej.
- **Ograniczenie słownika.** System rozpoznaje tylko dania, które weszły do puli klas. Nieznane danie zostanie przypisane do najbardziej podobnej znanej klasy.
- **Bezpieczeństwo pliku modelu.** `food_recognizer.joblib` jest serializowany przez `joblib`/`pickle`. Nie wczytuj plików modelu z niezaufanych źródeł.
- **Zgodność ze starszymi plikami.** Modele zapisane przez wcześniejszą (wielozadaniową) wersję kodu nie są zgodne z tą wersją. Wytrenuj model ponownie.

---

## 14. Rozwiązywanie problemów

| Objaw | Możliwa przyczyna i rozwiązanie |
|---|---|
| `Brak metadata.parquet` | nie uruchomiono etapu 1: wykonaj `01_prepare_data.py` |
| Bardzo mało pobranych obrazów | wiele martwych linków lub blokada sieci: sprawdź komunikat „Pobrano X / Y", zmniejsz `--workers`, sprawdź połączenie |
| `MemoryError` / brak RAM przy tworzeniu tablicy obrazów | zmniejsz `--img-size` (np. 96 lub 64) lub użyj `--max-per-class` i `--top-dishes` w etapie 1 |
| Trening bardzo wolny | brak GPU: zmniejsz `--img-size`, `--width`, `--epochs`, `--folds` lub użyj Colab/Kaggle |
| `AttributeError: … GradScaler` | zbyt stara wersja PyTorcha: `pip install -U "torch>=2.3"` |
| `TypeError: … flagging_mode` | zbyt stara wersja Gradio: `pip install -U "gradio>=5.0"` |
| Strata walidacyjna rośnie, a uczenia maleje | przeuczenie: zwiększ `dropout`/`weight_decay`, zmniejsz `--width`, dodaj dane |
| Bardzo niska dokładność dania | zbyt wiele klas lub zbyt mało przykładów na klasę: zwiększ `--min-per-class`, zmniejsz `--top-dishes`, sprawdź `training_curves_fold1.png` |
| Błąd o zbyt małej liczbie zdjęć na danie | liczba foldów większa niż liczba zdjęć najrzadszego dania: zmniejsz `--folds` albo uruchom skrypt 01 z większym `--min-per-class` |
| Błąd wczytania `.joblib` | inna wersja Pythona lub bibliotek niż przy zapisie albo model z wcześniejszej wersji kodu: użyj tych samych wersji lub wytrenuj model ponownie |

---

## 15. Możliwe rozszerzenia

- **Obsługa niezbalansowania klas:** ważona strata lub funkcja *focal loss*.
- **Wykrywanie duplikatów obrazów** (skróty percepcyjne) przed podziałem na foldy.
- **Uśrednianie predykcji** dla zdjęcia i jego odbicia lustrzanego (*test-time augmentation*) albo zespół modeli z rund walidacji krzyżowej.
- **Testy statystyczne** (Friedman, Wilcoxon) przy porównywaniu wariantów modelu na tych samych foldach.
- **Łączenie podobnych nazw dań** (np. klasteryzacja nazw), aby ograniczyć niejednoznaczność etykiet.

---

## 16. Bibliografia

**Dane:** karta zbioru MM-Food-100K na Hugging Face (https://huggingface.co/datasets/Humanbased-AI/MM-Food-100K). Warunki licencyjne zbioru należy sprawdzić na tej karcie przed publikacją wyników.

**Metody:**

- He K., Zhang X., Ren S., Sun J. *Deep Residual Learning for Image Recognition*. CVPR 2016 (sieci rezydualne).
- Loshchilov I., Hutter F. *Decoupled Weight Decay Regularization*. ICLR 2019 (AdamW).
- Smith L. N., Topin N. *Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates*. 2018, arXiv:1708.07120 (harmonogram One-Cycle).
- Szegedy C., Vanhoucke V., Ioffe S., Shlens J., Wojna Z. *Rethinking the Inception Architecture for Computer Vision*. CVPR 2016 (wygładzanie etykiet).
- Ioffe S., Szegedy C. *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML 2015.
- Srivastava N. i in. *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*. JMLR 2014.
