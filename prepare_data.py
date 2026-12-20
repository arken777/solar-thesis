"""przygotowanie danych Folsom

wejście (folder --raw-dir):
Folsom_irradiance.csv, Folsom_weather.csv (opcjonalnie)
rozpakowane zdjęcia nieba z Folsom_sky_images_{2014,2015,2016}.tar.bz2

wyjście (folder --out-dir):
images_<rozmiar>.npy  - wszystkie zdjęcia przeskalowane, czytane przez memmap
minutes.parquet       - tabela minutowa: GHI, GHI czystego nieba, k, geometria słońca, pogoda, indeks zdjęcia, podział
meta.json             - kolumny cech, statystyki normalizacji, ustawienia

użycie:
python prepare_data.py --raw-dir data/raw --out-dir data/processed --img-size 64
"""
import argparse
import json
import os
import re
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
import pvlib
from PIL import Image
from tqdm import tqdm
import common as C

TS_RE = re.compile(r"(\d{8})[_\-T]?(\d{6})")
IMG_EXT = {".jpg", ".jpeg", ".png"}


#pliki CSV
def _find_col(cols, *keys):
    for c in cols:
        lc = c.lower()
        if any(k in lc for k in keys):
            return c
    return None


def read_minute_csv(path):
    df = pd.read_csv(path, na_values=["NAN", "NaN", "nan", ""])
    tcol = _find_col(df.columns, "time", "date")
    if tcol is None:
        raise ValueError(f"{path}: nie znaleziono kolumny z czasem, kolumny: {list(df.columns)}")
    df[tcol] = pd.to_datetime(df[tcol], utc=True).dt.floor("min")
    df = df.drop_duplicates(tcol).set_index(tcol).sort_index()
    df.index.name = "time"
    return df


#zdjęcia
def list_images(raw_dir, time_source, offset_sec=0.0):
    rows = []
    for p in Path(raw_dir).rglob("*"):
        if p.suffix.lower() not in IMG_EXT:
            continue
        m = TS_RE.search(p.name)
        ts_name = None
        if m:
            ts_name = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        ts_mtime = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)
        rows.append((str(p), ts_name, ts_mtime))
    if not rows:
        raise SystemExit(f"Brak zdjęć w {raw_dir}")
    raw_dir = Path(raw_dir)
    df = pd.DataFrame(rows, columns=["path", "ts_name", "ts_mtime"])
    df["ts_name"] = pd.to_datetime(df["ts_name"], utc=True)
    df["ts_mtime"] = pd.to_datetime(df["ts_mtime"], utc=True)

    # diagnostyka (różnica między czasem z nazwy pliku a datą modyfikacji)
    both = df.dropna(subset=["ts_name"])
    if len(both):
        d = (both["ts_mtime"] - both["ts_name"]).dt.total_seconds()
        print(f"[czas] mtime - nazwa pliku [s]: mediana={d.median():.1f}, p5={d.quantile(.05):.1f}, "
              f"p95={d.quantile(.95):.1f}. Jeśli to duże i stałe, rozważ --time-source mtime.")

    #diagnostyka (ile zdjęć w każdym podfolderze data/raw i z którego roku)
    rel_top = df["path"].map(lambda q: Path(q).relative_to(raw_dir).parts[0])
    print("[zdjęcia] liczba plików wg folderu:", rel_top.value_counts().sort_index().to_dict())
    bad_name = df["ts_name"].isna()
    if bad_name.any():
        print(f"[zdjęcia] UWAGA: {int(bad_name.sum())} plików ma nazwę bez daty, np. {df.loc[bad_name, 'path'].iloc[0]}"
              " -> dla nich użyto daty modyfikacji")

    if time_source == "mtime":
        df["ts"] = df["ts_mtime"]
    else:
        df["ts"] = df["ts_name"].fillna(df["ts_mtime"])
    if offset_sec:
        df["ts"] = df["ts"] + pd.Timedelta(seconds=offset_sec)
        print(f"[czas] przesunięto czas zdjęć o {offset_sec:+.0f} s")
    df["time"] = df["ts"].dt.round("min")
    print("[zdjęcia] liczba zdjęć wg roku:", df["time"].dt.year.value_counts().sort_index().to_dict())
    df = df.sort_values("ts").drop_duplicates("time").reset_index(drop=True)
    print(f"[zdjęcia] {len(df)} zdjęć, {df['time'].min()} .. {df['time'].max()}")
    return df[["path", "time", "ts_name", "ts_mtime"]]


def _load_one(args):
    path, size = args
    try:
        im = Image.open(path).convert("RGB")
    except Exception:
        return None
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    im = im.crop((left, top, left + s, top + s))
    im = im.resize((size, size), Image.BILINEAR, reducing_gap=3.0)
    a = np.asarray(im, dtype=np.uint8).copy()
    #maska koła
    yy, xx = np.mgrid[:size, :size]
    r = (size - 1) / 2
    a[(yy - r) ** 2 + (xx - r) ** 2 > r * r] = 0
    return a, float(a.mean())


def process_images(img_df, out_path, size, workers):
    n = len(img_df)
    arr = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    ok = np.ones(n, dtype=bool)
    bright = np.full(n, np.nan, dtype=np.float32)
    jobs = [(p, size) for p in img_df["path"]]
    with Pool(workers) as pool:
        for i, res in enumerate(tqdm(pool.imap(_load_one, jobs, chunksize=64), total=n, desc="zdjęcia")):
            if res is None:
                ok[i] = False
            else:
                arr[i], bright[i] = res
    arr.flush()
    img_df["brightness"] = bright
    if (~ok).sum():
        print(f"[zdjęcia] {int((~ok).sum())} uszkodzonych plików pominięto")
    return ok


# ---------------------------------------------------------------- tabela minutowa
def sky_class(k, window):
    """klasa nieba dla okna kończącego się w danej minucie"""
    s = pd.Series(k)
    mean = s.rolling(window, min_periods=window // 2).mean().to_numpy()
    std = s.rolling(window, min_periods=window // 2).std().to_numpy()
    cls = np.full(len(k), -1, dtype=np.int8)
    valid = np.isfinite(mean) & np.isfinite(std)
    var = valid & (std > C.VAR_STD)
    clear = valid & ~var & (mean >= C.CLEAR_K)
    over = valid & ~var & (mean <= C.OVERCAST_K)
    mid = valid & ~var & ~clear & ~over
    cls[clear], cls[over], cls[var], cls[mid] = 0, 1, 2, 3
    return cls


def build_minutes(irr, weather, img_df, img_ok):
    start = min(irr.index.min(), img_df["time"].min()).floor("D")
    end = max(irr.index.max(), img_df["time"].max()).ceil("D")
    idx = pd.date_range(start, end, freq="min", tz="UTC", inclusive="left")
    m = pd.DataFrame(index=idx)
    m.index.name = "time"

    ghi_col = _find_col(irr.columns, "ghi")
    m["ghi"] = irr[ghi_col].reindex(idx).clip(lower=0)

    loc = pvlib.location.Location(C.FOLSOM_LAT, C.FOLSOM_LON, altitude=C.FOLSOM_ALT, tz="UTC")
    sp = loc.get_solarposition(idx)
    cs = loc.get_clearsky(idx, model="ineichen", solar_position=sp)
    m["ghi_clear"] = cs["ghi"].to_numpy()
    m["clear_den"] = np.maximum(m["ghi_clear"], C.CLEAR_MIN)
    m["k"] = (m["ghi"] / m["clear_den"]).clip(0, C.K_MAX)
    m["zenith"] = sp["apparent_zenith"].to_numpy()
    az = np.deg2rad(sp["azimuth"].to_numpy())
    m["cos_zen"] = np.cos(np.deg2rad(m["zenith"])).clip(-1, 1)
    m["sin_az"], m["cos_az"] = np.sin(az), np.cos(az)
    local = idx.tz_convert(C.LOCAL_TZ)
    tod = (local.hour * 60 + local.minute) / 1440.0
    m["sin_tod"], m["cos_tod"] = np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod)

    weather_cols = []
    if weather is not None:
        for c in weather.columns:
            if pd.api.types.is_numeric_dtype(weather[c]):
                name = "w_" + re.sub(r"\W+", "_", c.strip()).lower()
                m[name] = weather[c].reindex(idx)
                weather_cols.append(name)

    img_idx = np.full(len(idx), -1, dtype=np.int64)
    pos = idx.get_indexer(img_df["time"])
    good = (pos >= 0) & img_ok
    img_idx[pos[good]] = np.arange(len(img_df))[good]
    m["img_idx"] = img_idx

    m["sky_class"] = sky_class(m["k"].to_numpy(), C.SKY_WINDOW_MIN)

    #podział po dniach lokalnych żeby sąsiednie minuty nie trafiały do różnych zbiorów
    ldate = local.normalize()
    year = local.year
    doy = local.day_of_year
    split = np.where(year == C.TEST_YEAR, "test", np.where(doy % C.VAL_EVERY_NTH_DAY == 0, "val", "train"))
    m["split"] = pd.Categorical(split, categories=["train", "val", "test"])
    m["local_date"] = ldate.tz_localize(None)
    return m, weather_cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--img-size", type=int, default=64)
    ap.add_argument("--time-source", choices=["filename", "mtime"], default="filename")
    ap.add_argument("--time-offset-sec", type=float, default=0.0,
                    help="przesunięcie czasu zdjęć w sekundach (dodatnie = później), wynik z tools/check_time_alignment.py")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()

    raw = Path(a.raw_dir)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = C.processed_paths(out, a.img_size)

    irr = read_minute_csv(raw / "Folsom_irradiance.csv")
    wpath = raw / "Folsom_weather.csv"
    weather = read_minute_csv(wpath) if wpath.exists() else None
    print(f"[csv] irradiancja: {len(irr)} wierszy, kolumny {list(irr.columns)}")
    if weather is not None:
        print(f"[csv] pogoda: {len(weather)} wierszy, kolumny {list(weather.columns)}")

    img_df = list_images(raw, a.time_source, a.time_offset_sec)
    img_ok = process_images(img_df, paths["images"], a.img_size, a.workers)

    m, wcols = build_minutes(irr, weather, img_df, img_ok)

    tr = m["split"] == "train"
    wstats = {c: [float(m.loc[tr, c].mean()), float(m.loc[tr, c].std() or 1.0)] for c in wcols}
    m.to_parquet(paths["minutes"])
    img_df.assign(ok=img_ok).to_parquet(out / "images_index.parquet")  # do tools/check_time_alignment.py
    meta = {
        "img_size": a.img_size,
        "time_source": a.time_source,
        "time_offset_sec": a.time_offset_sec,
        "n_images": int(len(img_df)),
        "weather_cols": wcols,
        "weather_stats": wstats,
        "base_feature_cols": ["k", "cos_zen", "sin_az", "cos_az", "sin_tod", "cos_tod"],
    }
    paths["meta"].write_text(json.dumps(meta, indent=2))

    has = (m["img_idx"] >= 0) & m["ghi"].notna()
    counts = m[has].groupby("split", observed=True).size().to_dict()
    print("[gotowe] minut ze zdjęciem i GHI:", counts)
    if not counts.get("test"):
        print(f"[UWAGA] brak danych testowych ({C.TEST_YEAR}). Sprawdź, czy zdjęcia z {C.TEST_YEAR} są rozpakowane w {raw}")
    print("[gotowe] klasy nieba (minuty ze zdjęciem):",
          m[has]["sky_class"].map(lambda c: C.SKY_CLASSES[c] if c >= 0 else "brak").value_counts().to_dict())


if __name__ == "__main__":
    main()
