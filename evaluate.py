"""porównanie wszystkich wytrenowanych modeli względem persistence zbiorze testowym (2016)

python evaluate.py      # wszystkie runs/*/best.pt
python evaluate.py --runs runs/sunset_h15_f16s1_64px

wyniki w results/:
metrics.csv          RMSE, MAE, MBE, nRMSE, forecast skill
summary.md           tabela główna
rmse_by_class.png    wykres RMSE wg klasy nieba
pred_<run>.npz       predykcje (do późniejszego porównania z wersjami ONNX FP16/INT8)
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import common as C
from dataset import Folsom, FolsomDataset
from models import build_model
from train import predict


def metrics(pred, true):
    e = pred - true
    rmse = float(np.sqrt(np.mean(e ** 2)))
    return {"n": int(len(e)), "rmse": rmse, "mae": float(np.mean(np.abs(e))), "mbe": float(np.mean(e)),
            "nrmse_%": 100 * rmse / float(np.mean(true)) if np.mean(true) > 0 else np.nan}


def groups(arr):
    yield "ogółem", np.ones(len(arr["ghi"]), bool)
    for i, name in enumerate(C.SKY_CLASSES):
        yield name, arr["sky"] == i
    yield "nisko_slonce", arr["zenith"] > C.LOW_SUN_ZENITH


def score(name, horizon, ghi_pred, arr, ref_rmse=None):
    rows = []
    for g, mask in groups(arr):
        if mask.sum() == 0:
            continue
        r = metrics(ghi_pred[mask], arr["ghi"][mask])
        r.update(model=name, horizon=horizon, group=g)
        if ref_rmse is not None and g in ref_rmse:
            r["skill_%"] = 100 * (1 - r["rmse"] / ref_rmse[g])
        rows.append(r)
    return rows


@torch.no_grad()
def latency_ms(model, sample, device, reps=50):
    model.eval()
    x = [sample[k][None].to(device) for k in ("frames", "tel", "geo")]
    for _ in range(10):
        model(*x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        model(*x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    amp = device.type == "cuda"
    runs = [Path(r) for r in a.runs] if a.runs else sorted(p.parent for p in Path(a.runs_dir).glob("*/best.pt"))
    if not runs:
        raise SystemExit("Brak wytrenowanych modeli (runs/*/best.pt)")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows, info, done_baselines, cache = [], [], set(), {}
    for run in runs:
        ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        cfg = ck["config"]
        use_k = cfg.get("use_k", True)
        key = (cfg["img_size"], cfg["frames"], cfg["step"], cfg["weather"], use_k)
        if key not in cache:
            cache[key] = Folsom(a.data_dir, cfg["img_size"], cfg["frames"], cfg["step"], (0, 15), cfg["weather"], use_k)
        src = cache[key]
        h = cfg["horizon"]
        ds = FolsomDataset(src, "test", h)
        arr = ds.eval_arrays()

        # punkty odniesienia
        bkey = (h,) + key[:3]
        tag = f"[f{cfg['frames']}s{cfg['step']}]"
        if h > 0:
            #prognoza, odniesieniem jest smart persistence
            sp = arr["k_now"] * arr["clear_den"]
            baselines = {f"persystencja {tag}": arr["ghi_now"], f"smart_persistence {tag}": sp}
        else:
            #estymacja bieżąca bez czujnika, odniesienie to model czystego nieba
            sp = arr["clear_den"].copy()
            baselines = {f"model_czystego_nieba {tag}": sp}
        ref = {g: metrics(sp[m], arr["ghi"][m])["rmse"] for g, m in groups(arr) if m.sum()}
        if bkey not in done_baselines:
            done_baselines.add(bkey)
            for bname, bpred in baselines.items():
                rows += score(bname, h, bpred, arr, ref)

        model = build_model(cfg["model"], cfg["frames"], cfg["tel_dim"], cfg["geo_dim"], cfg["img_size"], False,
                        cfg.get("residual", False))
        model.load_state_dict(ck["state_dict"])
        model.to(device)
        dl = DataLoader(ds, a.batch_size, shuffle=False, num_workers=a.workers, pin_memory=amp)
        k_pred = predict(model, dl, device, amp)
        ghi_pred = np.clip(k_pred, 0, None) * arr["clear_den"]
        rows += score(run.name, h, ghi_pred, arr, ref)
        np.savez_compressed(out / f"pred_{run.name}.npz", k_pred=k_pred, ghi_pred=ghi_pred, **arr)
        info.append({"model": run.name, "params_M": cfg["n_params"] / 1e6,
                     f"latencja_{device.type}_b1_ms": latency_ms(model, ds[0], device)})
        print(f"[ocena] {run.name}: RMSE {metrics(ghi_pred, arr['ghi'])['rmse']:.2f} W/m2, "
              f"odniesienie {ref['ogółem']:.2f} W/m2")

    df = pd.DataFrame(rows)
    cols = ["model", "horizon", "group", "n", "rmse", "mae", "mbe", "nrmse_%", "skill_%"]
    df = df[cols].sort_values(["horizon", "group", "rmse"])
    df.to_csv(out / "metrics.csv", index=False)
    inf = pd.DataFrame(info)
    inf.to_csv(out / "model_info.csv", index=False)

    main_tab = df[df.group == "ogółem"].merge(inf, on="model", how="left")
    with open(out / "summary.md", "w", encoding="utf-8") as f:
        f.write("# Wyniki na zbiorze testowym (2016)\n\n")
        f.write(main_tab.round(2).to_markdown(index=False))
        f.write("\n\n## RMSE [W/m2] wg klasy nieba\n\n")
        piv = df.pivot_table(index=["horizon", "model"], columns="group", values="rmse").round(1)
        f.write(piv.to_markdown())
        f.write("\n")
    print((out / "summary.md").read_text(encoding="utf-8"))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for h in sorted(df.horizon.unique()):
            p = df[df.horizon == h].pivot_table(index="group", columns="model", values="rmse")
            ax = p.plot.bar(figsize=(10, 5), rot=0)
            ax.set_ylabel("RMSE [W/m²]")
            ax.set_title(f"RMSE wg klasy nieba, horyzont {h} min")
            plt.tight_layout()
            plt.savefig(out / f"rmse_by_class_h{h}.png", dpi=150)
            plt.close()
    except Exception as e:
        print("[wykres] pominięto:", e)


if __name__ == "__main__":
    main()
