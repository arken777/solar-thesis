"""zbiór próbek do treningu i oceny

próbka zaczepiona w minucie t:
-zdjęcia z minut t-(F-1)*S, ..., t-S, t  (F = --frames, S = --step)
-telemetria w tych samych minutach: k, geometria słońca, pora dnia (opcjonalnie pogoda)
-geometria słońca w chwili celu t+h (obliczona)
-cel to clear-sky index k(t+h)
-GHI odtwarzamy jako k * clear_den(t+h)

"""
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import common as C

GEO_COLS = ["cos_zen", "sin_az", "cos_az"]


class Folsom:
    """wczytuje tabelę minutową i wyznacza poprawne punkty zaczepienia"""

    def __init__(self, data_dir, img_size, frames, step, horizons=(0, 15), use_weather=False, use_k=True):
        p = C.processed_paths(data_dir, img_size)
        self.meta = json.loads(p["meta"].read_text())
        self.images_path = str(p["images"])
        m = pd.read_parquet(p["minutes"])
        self.frames, self.step, self.horizons = frames, step, tuple(horizons)

        feat_cols = [c for c in self.meta["base_feature_cols"] if use_k or c != "k"]
        feats = m[feat_cols].to_numpy(np.float32)
        if use_weather and self.meta["weather_cols"]:
            w = []
            for c in self.meta["weather_cols"]:
                mu, sd = self.meta["weather_stats"][c]
                w.append(((m[c].to_numpy(np.float32) - mu) / (sd or 1.0)))
            w = np.nan_to_num(np.stack(w, 1), nan=0.0).astype(np.float32)
            feats = np.concatenate([feats, w], 1)
            feat_cols += self.meta["weather_cols"]
        self.feat_cols = feat_cols
        self.feats = feats
        self.geo = np.concatenate([m[GEO_COLS].to_numpy(np.float32),
                                   (m["ghi_clear"].to_numpy(np.float32) / 1000.0)[:, None]], 1)
        self.k = m["k"].to_numpy(np.float32)
        self.ghi = m["ghi"].to_numpy(np.float32)
        self.clear_den = m["clear_den"].to_numpy(np.float32)
        self.zenith = m["zenith"].to_numpy(np.float32)
        self.sky = m["sky_class"].to_numpy(np.int8)
        self.img_idx = m["img_idx"].to_numpy(np.int64)
        self.split = m["split"].astype(str).to_numpy()
        self.time = m.index

        n = len(m)
        offs = -np.arange(frames - 1, -1, -1) * step  # np. [-15,...,0]
        self.offsets = offs
        a = np.arange(n)
        valid = np.ones(n, bool)
        lo = -offs.min()
        hi = max(self.horizons)
        valid[:lo] = False
        if hi:
            valid[n - hi:] = False
        a_safe = np.clip(a, lo, n - 1 - hi)
        for o in offs:
            r = a_safe + o
            valid &= (self.img_idx[r] >= 0) & np.isfinite(self.k[r])
        for h in self.horizons:
            r = a_safe + h
            valid &= np.isfinite(self.ghi[r]) & np.isfinite(self.k[r])
        self.anchors = {s: a[valid & (self.split == s)] for s in ("train", "val", "test")}

    def summary(self):
        return {s: int(len(v)) for s, v in self.anchors.items()}

    @property
    def tel_dim(self):
        return self.feats.shape[1]

    @property
    def geo_dim(self):
        return self.geo.shape[1]


class FolsomDataset(Dataset):
    def __init__(self, src: Folsom, split, horizon, max_samples=None, seed=0):
        self.src, self.h = src, horizon
        anchors = src.anchors[split]
        if max_samples and len(anchors) > max_samples:
            rng = np.random.default_rng(seed)
            anchors = np.sort(rng.choice(anchors, max_samples, replace=False))
        self.anchors = anchors
        self._imgs = None
        self.mean = torch.tensor(C.IMAGENET_MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(C.IMAGENET_STD).view(1, 3, 1, 1)

    def __len__(self):
        return len(self.anchors)

    def _images(self):
        if self._imgs is None:
            self._imgs = np.load(self.src.images_path, mmap_mode="r")
        return self._imgs

    def __getitem__(self, i):
        s, a = self.src, int(self.anchors[i])
        rows = a + s.offsets
        t = a + self.h
        imgs = np.asarray(self._images()[s.img_idx[rows]])
        x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - self.mean) / self.std
        return {
            "frames": x,
            "tel": torch.from_numpy(s.feats[rows]),
            "geo": torch.from_numpy(s.geo[t]),
            "y": torch.tensor(s.k[t]),
        }

    #tablice do oceny (w kolejności próbek)
    def eval_arrays(self):
        s, a = self.src, self.anchors
        t = a + self.h
        return {
            "anchor": a,
            "ghi": s.ghi[t],
            "clear_den": s.clear_den[t],
            "k_target": s.k[t],
            "k_now": s.k[a],
            "ghi_now": s.ghi[a],
            "zenith": s.zenith[t],
            "sky": s.sky[t],
        }
