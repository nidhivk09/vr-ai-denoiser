"""Comparison with Intel Open Image Denoise (OIDN) on the paper's test scenes.

Runs on any machine with a CPU build of the renderer (no CUDA needed):

  render   re-render the four test scenes of the paper's dataset (same procedural scenes:
           seed 2024, 24 scenes, same split) at 512^2, 1/4/8 spp and a 2048 spp reference,
           into --data (not dataset/raw, so the local training data is left alone).
           A CPU render has a different noise pattern from the GPU one, so every method
           is evaluated on these images, ours included: a like-for-like comparison.
  oidn     denoise each eye with oidnDenoise (RT filter, HDR, albedo + normal,
           --clean_aux because our auxiliary buffers are noise-free, quality high).
  figure   crops for the paper (input, OIDN, ours, reference and their stereo differences)
  eval     PSNR / SSIM / stereo disagreement (total, matched, unmatched) / stereo error
           for: noisy input, OIDN, OIDN + stereo average (see below), and our checkpoints.

    python scripts/compare_oidn.py render oidn eval --oidn /path/to/oidn-2.x/bin/oidnDenoise \
        --models xchg123=ckpt.pt ...

"OIDN + stereo average" averages each eye's OIDN output with the other eye's, warped and
masked (alpha = 0.5): the simplest cross-eye blend, applied after an off-the-shelf
denoiser. It is a crude stand-in for stereo post-filters such as Philippi et al. 2023, not
a reimplementation of their method.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.quality_metrics import display, stereo_metrics  # noqa: E402
from common.exr import read_exr, write_exr  # noqa: E402
from dataset.generate_dataset import assign_splits, make_scene, render  # noqa: E402
from denoiser.dataset import load_scene_pair  # noqa: E402
from denoiser.model import denoise_full, load_checkpoint, pair_input  # noqa: E402
from denoiser.losses import visibility_masks, warp_left_to_right, warp_right_to_left  # noqa: E402

SPPS = (1, 4, 8)


def write_pfm(path: Path, img: np.ndarray) -> None:
    """img: (H, W, 3) float32, top row first. PFM stores rows bottom to top."""
    h, w, _ = img.shape
    with open(path, "wb") as f:
        f.write(f"PF\n{w} {h}\n-1.0\n".encode())
        f.write(np.ascontiguousarray(img[::-1], dtype="<f4").tobytes())


def read_pfm(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        assert f.readline().strip() == b"PF"
        w, h = map(int, f.readline().split())
        scale = float(f.readline())
        data = np.frombuffer(f.read(), dtype="<f4" if scale < 0 else ">f4").reshape(h, w, 3)
    return data[::-1].astype(np.float32).copy()


def step_render(a):
    ids = [f"scene_{i:03d}" for i in range(24)]
    splits = assign_splits(ids, 0.15, 0.15, 2024)
    test = sorted(s for s in ids if splits[s] == "test")
    a.data.mkdir(parents=True, exist_ok=True)
    renderer = ROOT / "build-mac/renderer/pathtracer" if a.renderer is None else Path(a.renderer)
    opts = SimpleNamespace(width=512, height=512, max_depth=8, clamp=8.0, ipd=0.063, device="cpu",
                           previews=False, overwrite=False)
    for sid in test:
        scene_file = a.data / f"{sid}.scene"
        scene_file.write_text(make_scene(int(sid.split("_")[1]), 2024))
        t = render(renderer, scene_file, a.data / sid / "gt", 2048, 7, opts)  # seeds as in generate_dataset
        for spp in SPPS:
            t += render(renderer, scene_file, a.data / sid / f"spp_{spp:04d}", spp, 100 + spp, opts)
        print(f"{sid}: {t:.0f} s", flush=True)
    manifest = {"width": 512, "height": 512, "noisy_spp": list(SPPS), "gt_spp": 2048, "clamp": 8.0,
                "ipd": 0.063, "max_depth": 8, "seed": 2024, "rendered_on": "cpu",
                "scenes": [{"id": s, "split": "test", "scene_file": str(a.data / f"{s}.scene")} for s in test]}
    (a.data / "manifest.json").write_text(json.dumps(manifest, indent=2))


def test_scenes(a):
    return [s["id"] for s in json.loads((a.data / "manifest.json").read_text())["scenes"]]


def step_oidn(a):
    if a.oidn is None:
        raise SystemExit("--oidn path/to/oidnDenoise is required for the oidn step")
    times = []
    for sid in test_scenes(a):
        for spp in SPPS:
            d = a.data / sid / f"spp_{spp:04d}"
            for eye in ("left", "right"):
                out = d / f"{eye}_oidn.exr"
                write_pfm(d / f"{eye}_color.pfm", read_exr(d / f"{eye}_color.exr")[..., :3])
                write_pfm(d / f"{eye}_albedo.pfm", read_exr(d / f"{eye}_albedo.exr")[..., :3])
                normal = read_exr(d / f"{eye}_normal.exr")[..., :3] * 2.0 - 1.0  # stored encoded to [0,1]
                write_pfm(d / f"{eye}_normal.pfm", normal)
                cmd = [a.oidn, "-f", "RT", "--hdr", d / f"{eye}_color.pfm", "--alb", d / f"{eye}_albedo.pfm",
                       "--nrm", d / f"{eye}_normal.pfm", "--clean_aux", "-q", "high", "-d", a.oidn_device,
                       "-o", d / f"{eye}_oidn.pfm"]
                t0 = time.perf_counter()
                subprocess.run([str(c) for c in cmd], check=True, capture_output=True)
                times.append(time.perf_counter() - t0)
                write_exr(out, read_pfm(d / f"{eye}_oidn.pfm"))
                for name in ("color", "albedo", "normal", "oidn"):
                    (d / f"{eye}_{name}.pfm").unlink()
        print(f"{sid}: OIDN done", flush=True)
    print(f"oidnDenoise wall time per eye (incl. process start and file I/O): median "
          f"{sorted(times)[len(times) // 2]:.2f} s")


def stereo_average(left, right, ld, rd):
    """Each eye averaged with the other eye's image warped into it, where mutually visible."""
    lm, rm = visibility_masks(ld, rd)
    r_in_l, _ = warp_right_to_left(right, ld)
    l_in_r, _ = warp_left_to_right(left, rd)
    return left + 0.5 * lm * (r_in_l - left), right + 0.5 * rm * (l_in_r - right)


@torch.no_grad()
def step_eval(a):
    dev = torch.device(a.device)
    models = {}
    for entry in a.models:
        name, path = entry.rsplit("=", 1)
        models[name], _ = load_checkpoint(path, dev)
    rows = []
    for sid in test_scenes(a):
        for spp in SPPS:
            s = load_scene_pair(sid, spp, a.data)
            gl, gr, ld, rd = s["left_target"], s["right_target"], s["left_disp"], s["right_disp"]
            d = a.data / sid / f"spp_{spp:04d}"
            ol = torch.from_numpy(read_exr(d / "left_oidn.exr")[..., :3]).permute(2, 0, 1)[None]
            orr = torch.from_numpy(read_exr(d / "right_oidn.exr")[..., :3]).permute(2, 0, 1)[None]
            outs = {"noisy": (s["left_input"][:, :3], s["right_input"][:, :3]), "OIDN": (ol, orr),
                    "OIDN + stereo average": stereo_average(ol, orr, ld, rd)}
            for name, model in models.items():
                x = pair_input(model, s["left_input"], s["right_input"], ld, rd).to(dev)
                y = denoise_full(model, x).float().cpu()
                outs[name] = (y[0:1], y[1:2])
            outs["reference"] = (gl, gr)
            for name, (l, r) in outs.items():
                rows.append({"scene": sid, "spp": spp, "method": name,
                             **stereo_metrics(l.float(), r.float(), gl, gr, ld, rd)})
        print(f"{sid}: evaluated", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["spp"])].append(r)
    keys = [k for k in rows[0] if k not in ("scene", "spp", "method")]
    summary = [{"method": m, "spp": spp, "n": len(rs), **{k: sum(r[k] for r in rs) / len(rs) for k in keys}}
               for (m, spp), rs in groups.items()]
    with open(a.out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"\n{'method':>26} {'spp':>3} {'PSNR':>6} {'SSIM':>6} {'D':>6} {'D_m':>6} {'D_u':>6} {'err':>6} {'err_u':>6}")
    for r in summary:
        print(f"{r['method']:>26} {r['spp']:>3} {r['psnr']:6.2f} {r['ssim']:6.4f} {1e3 * r['disagreement']:6.3f} "
              f"{1e3 * r['dis_matched']:6.3f} {1e3 * r['dis_unmatched']:6.2f} {1e3 * r['dis_err']:6.3f} "
              f"{1e3 * r['dis_err_unmatched']:6.2f}")
    print(f"wrote {a.out / 'summary.csv'}")


# (scene, spp, x, y): crops with soft shadows and curved silhouettes, size FIG_CROP
FIG_CROPS = [("scene_002", 1, 250, 175), ("scene_010", 4, 150, 225)]
FIG_CROP = 210


@torch.no_grad()
def step_figure(a):
    """Crops for the paper: input, OIDN, ours, reference, and |L - warp(R)| x8 for OIDN, ours and
    the reference. Writes PNGs to --fig-out and the per-crop PSNR / disagreement to crops.json."""
    from PIL import Image
    if not a.models:
        raise SystemExit("figure needs one --models entry (our model)")
    name, path = a.models[0].rsplit("=", 1)
    model, _ = load_checkpoint(path, torch.device(a.device))
    a.fig_out.mkdir(parents=True, exist_ok=True)
    info = []
    for sid, spp, x, y in FIG_CROPS:
        s = load_scene_pair(sid, spp, a.data)
        ld, rd, gl, gr = s["left_disp"], s["right_disp"], s["left_target"], s["right_target"]
        out = denoise_full(model, pair_input(model, s["left_input"], s["right_input"], ld, rd).to(a.device)).float().cpu()
        d = a.data / sid / f"spp_{spp:04d}"
        oidn = [torch.from_numpy(read_exr(d / f"{e}_oidn.exr")[..., :3].copy()).permute(2, 0, 1)[None]
                for e in ("left", "right")]
        pairs = {"input": (s["left_input"][:, :3], s["right_input"][:, :3]), "oidn": tuple(oidn),
                 "ours": (out[0:1], out[1:2]), "reference": (gl, gr)}
        lm, _ = visibility_masks(ld, rd)
        sl = (slice(None), slice(None), slice(y, y + FIG_CROP), slice(x, x + FIG_CROP))
        entry = {"scene": sid, "spp": spp, "x": x, "y": y, "size": FIG_CROP}
        for key, (l, r) in pairs.items():
            img = display(l)[sl][0].permute(1, 2, 0).numpy()
            Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(a.fig_out / f"{sid}_{spp}_{key}.png")
            r_in_l, _ = warp_right_to_left(display(r), ld)
            diff = (display(l) - r_in_l).abs().mean(dim=1, keepdim=True) * lm
            Image.fromarray((torch.clamp(diff[sl][0, 0] * 8, 0, 1).numpy() * 255 + 0.5).astype(np.uint8)).save(
                a.fig_out / f"{sid}_{spp}_{key}_diff.png")
            mse = ((display(l) - display(gl))[sl] ** 2).mean().item()
            entry[key] = {"psnr": 99.0 if mse <= 1e-10 else float(10 * np.log10(1 / mse)),
                          "disagreement": float(diff[sl].sum() / lm[sl].sum().clamp(min=1))}
        info.append(entry)
        print(sid, spp, {k: (round(v["psnr"], 2), round(1e3 * v["disagreement"], 2)) for k, v in entry.items()
                         if isinstance(v, dict)})
    (a.fig_out / "crops.json").write_text(json.dumps(info, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=["render", "oidn", "eval", "figure"])
    ap.add_argument("--data", type=Path, default=ROOT / "dataset/raw_oidn_test")
    ap.add_argument("--renderer", default=None, help="pathtracer binary (default build-mac/renderer/pathtracer)")
    ap.add_argument("--oidn", default=None, help="path to oidnDenoise")
    ap.add_argument("--oidn-device", default="cpu", help="cpu or metal")
    ap.add_argument("--models", nargs="*", default=[], help="name=checkpoint.pt")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks/results/oidn_comparison")
    ap.add_argument("--fig-out", type=Path, default=ROOT / "paper/figures/img/oidn")
    a = ap.parse_args()
    for step in a.steps:
        {"render": step_render, "oidn": step_oidn, "eval": step_eval, "figure": step_figure}[step](a)


if __name__ == "__main__":
    main()
