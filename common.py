"""Wspólne ustawienia i funkcje pomocnicze"""
from pathlib import Path

#współrzędne stacji Folsom
FOLSOM_LAT = 38.642
FOLSOM_LON = -121.148
FOLSOM_ALT = 100.0
LOCAL_TZ = "America/Los_Angeles"

#minimalna wartość GHI czystego nieba w mianowniku clear-sky index
#zakres, do którego przycinamy k. Zabezpiecza wschód i zachód słońca.
CLEAR_MIN = 10.0
K_MAX = 1.5

TEST_YEAR = 2016
VAL_EVERY_NTH_DAY = 5  # walidacja: co 5 dzień (lokalny) z lat 2014,2015

#klasy nieba wyznaczane z k w oknie 15 min
SKY_WINDOW_MIN = 15
VAR_STD = 0.05       #odchylenie std k = "zmienne"
CLEAR_K = 0.8        #średnie k powyżej = "czyste"
OVERCAST_K = 0.4     #średnie k poniżej = "zachmurzone"
SKY_CLASSES = ["czyste", "zachmurzone", "zmienne", "posrednie"]
LOW_SUN_ZENITH = 75.0  #kąt zenitalny > 75 = "nisko_slonce" (poranek/wieczór)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def processed_paths(out_dir, img_size):
    out = Path(out_dir)
    return {
        "images": out / f"images_{img_size}.npy",
        "minutes": out / "minutes.parquet",
        "meta": out / "meta.json",
    }
