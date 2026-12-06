"""Re-time inference with torch.cuda.synchronize(), 50 warm-up + 500 timed runs."""
import os
import sys
import time
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models.oda_gain import ODAGAIN
from src.baselines.brits import BRITS
from src.baselines.gru_d import GRUD
from src.baselines.cwgain import CWGAINGP
from src.baselines.saits_csdi import SAITS, CSDIDiffusion


def time_one(name, mod, fn, B, device, warmup=50, timed=500):
    n_params = sum(p.numel() for p in mod.parameters())
    with torch.no_grad():
        for _ in range(warmup):
            _ = fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(timed):
            _ = fn()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return {
        "batch_size": B,
        "model": name,
        "params": n_params,
        "n_warmup": warmup,
        "n_timed": timed,
        "ms_per_call": (dt / timed) * 1000.0,
        "ms_per_window": (dt / (timed * B)) * 1000.0,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA required for synchronized timing"
    rows = []
    # Single-window latency (B=1): 50 warm-up + 500 timed runs for all 6 models
    T, V = 336, 7
    for B in [1]:
        x = torch.randn(B, T, V, device=device)
        m = (torch.rand(B, T, V, device=device) > 0.2).float()
        z = x * m
        r = torch.rand(B, T, V, device=device)
        c = torch.rand(B, T, 1, device=device)
        tau = torch.randn(B, T, 4, device=device)

        oda = ODAGAIN(ablation_id="A4").to(device).eval()
        brits = BRITS(input_dim=7, hidden_dim=128).to(device).eval()
        grud = GRUD(input_dim=7, hidden_dim=128).to(device).eval()
        saits = SAITS(input_dim=7, d_model=64, n_heads=4, n_layers=2).to(device).eval()
        cwg = CWGAINGP(input_dim=7, hidden_dim=128).to(device).eval()
        csdi = CSDIDiffusion(input_dim=7, hidden_dim=64, n_steps=20).to(device).eval()

        specs = [
            ("ODA-GAIN (Gen A4)", oda.generator, lambda: oda(z, m, r_hat=r, c_hat=c, tau=tau)),
            ("BRITS", brits, lambda: brits(z, m, r)),
            ("GRU-D", grud, lambda: grud(z, m, r)),
            ("SAITS", saits, lambda: saits(z, m)),
            ("CWGAIN-GP (Gen)", cwg.generator, lambda: cwg(z, m)),
        ]
        if B == 1:
            specs.append(("CSDI (n_samples=50)", csdi, lambda: csdi.sample_point_prediction(z, m, n_samples=50)))
        for name, mod, fn in specs:
            r_dict = time_one(name, mod, fn, B, device, warmup=50, timed=500)
            rows.append(r_dict)
            print(f"B={B:2d} | {name:22s} | params={r_dict['params']:8,d} | ms/call={r_dict['ms_per_call']:7.3f} | ms/win={r_dict['ms_per_window']:7.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(os.path.dirname(__file__), "data", "efficiency_benchmark.csv"), index=False)


if __name__ == "__main__":
    main()
