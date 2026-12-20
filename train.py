"""trening jednego modelu dla jednego horyzontu

przykład:
python train.py --model sunset --horizon 15
python train.py --model cnn_lstm --horizon 15 --epochs 30 --batch-size 128

wynik: runs/<model>/best.pt, history.csv, config.json
najlepszy model wybierany po RMSE na zbiorze walidacyjnym
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset import Folsom, FolsomDataset
from models import MODELS, build_model


def run_name(a):
    return f"{a.model}_h{a.horizon}_f{a.frames}s{a.step}_{a.img_size}px" + ("_w" if a.weather else "")


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    out = []
    for b in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            p = model(b["frames"].to(device, non_blocking=True), b["tel"].to(device), b["geo"].to(device))
        out.append(p.float().cpu())
    return torch.cat(out).numpy()


def ghi_rmse(k_pred, arr):
    g = np.clip(k_pred, 0, None) * arr["clear_den"]
    return float(np.sqrt(np.mean((g - arr["ghi"]) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--img-size", type=int, default=64)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--step", type=int, default=1, help="odstęp między klatkami w minutach")
    ap.add_argument("--weather", action="store_true", help="dodaj kolumny z Folsom_weather.csv do telemetrii")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None, help="domyślnie 1e-3 (od zera) lub 3e-4 (pretrenowane)")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--max-train", type=int, default=None, help="ogranicz liczbę próbek (szybkie testy)")
    ap.add_argument("--max-val", type=int, default=50000, help="walidacja na losowym podzbiorze dla szybkości")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-residual", action="store_true",
                    help="dla h>0 przewiduj k wprost zamiast poprawki do smart persistence")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    amp = device.type == "cuda"
    torch.backends.cudnn.benchmark = True
    pretrained = not a.no_pretrained
    lr = a.lr or (3e-4 if a.model in ("resnet18", "mobilenet_v3_small", "mobilenet_v3_large") and pretrained else 1e-3)

    use_k = a.horizon > 0
    src = Folsom(a.data_dir, a.img_size, a.frames, a.step, horizons=(0, 15), use_weather=a.weather, use_k=use_k)
    print("[dane] liczba próbek:", src.summary(), "| cechy telemetrii:", src.feat_cols)
    tr = FolsomDataset(src, "train", a.horizon, a.max_train, a.seed)
    va = FolsomDataset(src, "val", a.horizon, a.max_val, a.seed)
    kw = dict(num_workers=a.workers, pin_memory=device.type == "cuda", persistent_workers=a.workers > 0)
    tl = DataLoader(tr, a.batch_size, shuffle=True, drop_last=True, **kw)
    vl = DataLoader(va, a.batch_size, shuffle=False, **kw)
    va_arr = va.eval_arrays()

    if not len(tr) or not len(va):
        raise SystemExit("Brak próbek treningowych lub walidacyjnych, sprawdź wynik prepare_data.py")
    if not len(src.anchors["test"]):
        print("[UWAGA] brak próbek testowych (2016): trening ruszy, ale evaluate.py nie będzie miał na czym liczyć")
    residual = use_k and not a.no_residual
    #punkt odniesienia na walidacji, żeby od razu widzieć, czy model jest lepszy
    ref = va_arr["k_now"] if use_k else np.ones_like(va_arr["k_now"])
    ref_name = "smart persistence" if use_k else "model czystego nieba"
    print(f"[odniesienie] {ref_name} na walidacji: RMSE {ghi_rmse(ref, va_arr):.2f} W/m2")
    model = build_model(a.model, a.frames, src.tel_dim, src.geo_dim, a.img_size, pretrained, residual).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"[model] {a.model}: {nparam / 1e6:.2f} M parametrów, urządzenie {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=a.weight_decay)
    total = a.epochs * len(tl)
    warm = min(500, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    loss_fn = torch.nn.MSELoss()

    out = Path(a.runs_dir) / run_name(a)
    out.mkdir(parents=True, exist_ok=True)
    cfg = vars(a) | {"lr": lr, "tel_dim": src.tel_dim, "geo_dim": src.geo_dim, "feat_cols": src.feat_cols,
                     "n_params": nparam, "pretrained": pretrained, "use_k": use_k, "residual": residual}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    best, bad = float("inf"), 0
    with open(out / "history.csv", "w", newline="") as fh:
        log = csv.writer(fh)
        log.writerow(["epoch", "train_mse_k", "val_rmse_ghi", "lr", "seconds"])
        for ep in range(1, a.epochs + 1):
            model.train()
            t0, run, n = time.time(), 0.0, 0
            for b in tqdm(tl, desc=f"epoka {ep}/{a.epochs}", leave=False):
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    p = model(b["frames"].to(device, non_blocking=True), b["tel"].to(device), b["geo"].to(device))
                loss = loss_fn(p.float(), b["y"].to(device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                run += loss.item()
                n += 1
            val = ghi_rmse(predict(model, vl, device, amp), va_arr)
            dt = time.time() - t0
            log.writerow([ep, run / max(n, 1), val, opt.param_groups[0]["lr"], round(dt, 1)])
            fh.flush()
            mark = ""
            if val < best:
                best, bad = val, 0
                torch.save({"state_dict": model.state_dict(), "config": cfg, "val_rmse": val}, out / "best.pt")
                mark = " *"
            else:
                bad += 1
            print(f"epoka {ep}: train MSE(k)={run / max(n, 1):.4f}  val RMSE={val:.2f} W/m2  ({dt:.0f} s){mark}")
            if bad >= a.patience:
                print("[stop] brak poprawy, wczesne zatrzymanie")
                break
    print(f"[gotowe] najlepszy val RMSE {best:.2f} W/m2 -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
