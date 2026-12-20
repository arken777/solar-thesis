"""sprawdza, które znaczniki czasu zdjęć (z nazwy pliku czy z daty modyfikacji) lepiej pasują do pomiarów GHI

kiedy chmura zasłania słońce, jasność zdjęcia i GHI zmieniają się w tej samej minucie
liczymy korelację zmian minutowych jasności zdjęcia i GHI przesuniętego o -5..+5 min
najwyższa korelacja przy przesunięciu 0 oznacza, że dany znacznik czasu jest dobrze wyrównany

python tools/check_time_alignment.py --data-dir data/processed
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--max-lag", type=int, default=5)
    a = ap.parse_args()
    d = Path(a.data_dir)
    idx = pd.read_parquet(d / "images_index.parquet")
    idx = idx[idx["ok"]]
    ghi = pd.read_parquet(d / "minutes.parquet", columns=["ghi"])["ghi"]
    dg = ghi.diff()

    names = {"ts_name": "nazwa pliku", "ts_mtime": "data modyfikacji",
             "time": "czas faktycznie użyty w prepare_data.py (po przesunięciu)"}
    for src in ("ts_name", "ts_mtime", "time"):
        s = idx.dropna(subset=[src])
        t = pd.to_datetime(s[src], utc=True).dt.round("min")
        b = pd.Series(s["brightness"].to_numpy(), index=t)
        b = b[~b.index.duplicated()].reindex(ghi.index)
        db = b.diff()
        res = {}
        for lag in range(-a.max_lag, a.max_lag + 1):
            x = pd.concat([db, dg.shift(-lag)], axis=1).dropna()
            res[lag] = float(np.corrcoef(x.iloc[:, 0], x.iloc[:, 1])[0, 1]) if len(x) > 100 else np.nan
        best = max(res, key=lambda k: -np.inf if np.isnan(res[k]) else res[k])
        name = names[src]
        print(f"\n[{name}] korelacja zmian jasności i GHI wg przesunięcia (min):")
        print("  " + "  ".join(f"{k:+d}:{v:.3f}" for k, v in res.items()))
        print(f"  najlepsze przesunięcie: {best:+d} min, korelacja {res[best]:.3f}")
    print("najlepsze przesunięcie +N min oznacza, że zmiana GHI następuje N min po czasie zdjęcia,")
    print("czyli czas zdjęć trzeba przesunąć o +N min (prepare_data.py --time-offset-sec N*60).")


if __name__ == "__main__":
    main()
