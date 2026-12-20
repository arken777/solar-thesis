# Estymacja promieniowania słonecznego z obrazów nieba (Folsom)

Kod do pracy inżynierskiej: przygotowanie danych Folsom, trening trzech typów modeli (SUNSET CNN, ResNet-18 / MobileNetV3, CNN+LSTM) na GPU i porównanie ich z punktami odniesienia na roku 2016.

## 1. Wymagane oprogramowanie

| Program | Wersja |
|---|---|
| Python | **3.12**   |
| IDE| np. PyCharm |
| Sterownik NVIDIA | aktualny (z obsługą CUDA 12.8) |
| PyTorch | z CUDA 12.8|

## 2. Konfiguracja projektu w PyCharmie

1. **File → Open** → wskaż folder `solar-thesis` (w nim znajdują się skrypty `.py`).
2. **Settings → Project → Python Interpreter → Add Interpreter → Add Local Interpreter → Virtualenv Environment → New**, Base interpreter: Python 3.12, lokalizacja `solar-thesis\venv`.
3. Otwórz **Terminal** w PyCharmie.
4. Zainstaluj PyTorch z CUDA komendą:
   ```
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   ```
5. Pozostałe biblioteki:
   ```
   pip install -r requirements.txt
   ```
6. Sprawdzenie GPU (powinno wypisać `True` i nazwę karty):
   ```
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

## 3. Dane Folsom

Pobierz z https://zenodo.org/records/2826939:

| Plik | Rozmiar |
|---|---|
| Folsom_irradiance.csv | 76,5 MB |
| Folsom_weather.csv (opcjonalne)| 138,8 MB |
| Folsom_sky_images_2014.tar.bz2 | 13,8 GB |
| Folsom_sky_images_2015.tar.bz2 | 16,9 GB |
| Folsom_sky_images_2016.tar.bz2 | 18,6 GB |

Potrzeba ok. 50 GB na archiwa i drugie tyle na rozpakowane zdjęcia.

### Foldery do utworzenia

Ręcznie należy stworzyć tylko `data\raw` i trzy foldery na zdjęcia. Reszta powstanie sama.

```
solar-thesis\
  prepare_data.py, train.py, ...   <- kod
  data\                            <- należy utworzyć
    raw\                           <- należy utworzyć
      Folsom_irradiance.csv        <- wrzuć
      Folsom_weather.csv           <- wrzuć
      images_2014\                 <- należy utworzyć, rozpakuj tu archiwum 2014
      images_2015\                 <- należy utworzyć, rozpakuj tu archiwum 2015
      images_2016\                 <- należy utworzyć, rozpakuj tu archiwum 2016
    processed\                     <- folder tworzy prepare_data.py
  runs\                            <- folder tworzy train.py
  results\                         <- folder tworzy evaluate.py
```

### Rozpakowanie

W terminalu PyCharma, z folderu `solar-thesis` (zakładam, że archiwa leżą w `data\raw`):

```
mkdir data\raw\images_2014, data\raw\images_2015, data\raw\images_2016
tar -xjf data\raw\Folsom_sky_images_2014.tar.bz2 -C data\raw\images_2014
tar -xjf data\raw\Folsom_sky_images_2015.tar.bz2 -C data\raw\images_2015
tar -xjf data\raw\Folsom_sky_images_2016.tar.bz2 -C data\raw\images_2016
```

- `-x` rozpakuj, `-j` format bz2, `-f` plik archiwum, `-C` folder docelowy.
- `tar` zachowuje datę modyfikacji plików, co jest potrzebne dla opcji `--time-source mtime`.

## 4. Uruchomienie krok po kroku

```
python prepare_data.py 
python tools\check_time_alignment.py (opcjonalne)
.\run_all.ps1
```

1. **Przygotowanie danych** tworzy `data\processed`.
2. **Kontrola czasu zdjęć** (opcjonalnie). Wynik powinien mieć najwyższą korelację przy przesunięciu 0.
4. **Pełny trening i ocena** wszystkich modeli.

Wyniki: `results\summary.md`, `results\metrics.csv`, `results\rmse_by_class*.png`.

## 5. Skrypty i opcje

### `prepare_data.py` – przygotowanie danych
Wczytuje CSV i zdjęcia, skaluje zdjęcia z maską koła, liczy GHI czystego nieba, clear-sky index k, klasy nieba i podział na train/val/test.

| Opcja | Domyślnie | Znaczenie |
|---|---|---|
| `--raw-dir` | `data/raw` | folder z surowymi danymi |
| `--out-dir` | `data/processed` | folder wyjściowy |
| `--img-size` | `64` | rozmiar zdjęć w pikselach (np. 128) |
| `--time-source` | `filename` | skąd brać czas zdjęcia: `filename` (nazwa pliku) lub `mtime` (data modyfikacji) |
| `--time-offset-sec` | `0` | przesunięcie czasu zdjęć w sekundach|
| `--workers` | liczba rdzeni − 1 | liczba procesów do wczytywania zdjęć |

### `tools/check_time_alignment.py` – kontrola wyrównania czasu
Liczy korelację zmian jasności zdjęć ze zmianami GHI przy przesunięciach −N..+N min.

| Opcja | Domyślnie | Znaczenie |
|---|---|---|
| `--data-dir` | `data/processed` | przygotowane dane |
| `--max-lag` | `5` | największe sprawdzane przesunięcie w minutach |

### `train.py` – trening jednego modelu dla jednego horyzontu
Zapisuje najlepszą epokę (najniższe RMSE na walidacji) do `runs\<model>_h<horyzont>_...\best.pt`.

| Opcja | Domyślnie | Znaczenie |
|---|---|---|
| `--model` | (wymagane) | `sunset`, `resnet18`, `mobilenet_v3_small`, `mobilenet_v3_large`, `cnn_lstm` |
| `--horizon` | `15` | horyzont w minutach|
| `--img-size` | `64` | musi być taki sam jak w `prepare_data.py` |
| `--frames` | `16` | liczba zdjęć na wejściu |
| `--step` | `1` | odstęp między zdjęciami w minutach (`--frames 8 --step 2` to też okno 15 min) |
| `--weather` | wył. | dodaje dane pogodowe do wejścia modelu |
| `--epochs` | `30` | maksymalna liczba epok |
| `--patience` | `6` | zatrzymanie, gdy walidacja nie poprawia się przez tyle epok |
| `--batch-size` | `128` | przy braku pamięci GPU lepiej zmienić na `64` |
| `--lr` | `1e-3` / `3e-4` | learning rate (od zera / sieci pretrenowane) |
| `--weight-decay` | `1e-4` | regularyzacja L2 |
| `--no-pretrained` | wył. | ResNet/MobileNet bez wag ImageNet |
| `--no-residual` | wył. | dla h=15 przewiduj k wprost zamiast poprawki do smart persistence |
| `--max-train` | wszystko | limit próbek treningowych (szybkie testy) |
| `--max-val` | `50000` | losowy podzbiór walidacji |
| `--workers` | `8` | procesy DataLoadera|
| `--seed` | `0` | ziarno losowości |
| `--runs-dir` | `runs` | gdzie zapisywać modele |
| `--data-dir` | `data/processed` | przygotowane dane |
| `--cpu` | wył. | wymuś CPU zamiast GPU |

**Horyzont 15:** model dostaje historię k z ostatnich 15 min i uczy się poprawki do smart persistence: k(t+15) = k(t) + f(x). Na starcie zwraca dokładnie smart persistence, więc każda poprawa to zysk z obrazów

### `evaluate.py` – ocena na 2016
Liczy RMSE, MAE, MBE, nRMSE i forecast skill ogółem, wg klasy nieba i przy niskim słońcu, rysuje wykresy, mierzy latencję. Punkty odniesienia: persystencja i smart persistence (h=15).

| Opcja | Domyślnie | Znaczenie |
|---|---|---|
| `--runs` | wszystkie | wybrane foldery, np. `--runs runs\sunset_h15_f16s1_64px` |
| `--runs-dir` | `runs` | gdzie szukać modeli |
| `--out-dir` | `results` | folder wyników |
| `--batch-size` | `128` | batch przy ocenie |
| `--workers` | `8` | procesy DataLoadera |
| `--data-dir` | `data/processed` | przygotowane dane |
| `--cpu` | wył. | ocena na CPU |

### `run_all.ps1` (Windows) / `run_all.sh` (Linux)
Trenuje modele `sunset`, `resnet18`, `mobilenet_v3_small`, `cnn_lstm` dla horyzontu 15, potem uruchamia `evaluate.py`.

### Pliki pomocnicze
- `dataset.py` – buduje próbki (zdjęcia z ostatnich 15 min + telemetria → k(t+h)).
- `models.py` – architektury modeli.
- `common.py` – stałe: współrzędne stacji, podział danych, progi klas nieba.
