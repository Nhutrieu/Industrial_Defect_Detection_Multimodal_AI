"""Run YOLOv8-Seg training sequentially for multiple MVTec products."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("products", nargs="+", choices=["cable", "capsule", "metal_nut", "screw", "tile"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[4]
    trainer = Path(__file__).with_name("train_tile_segmentation.py")

    for product in args.products:
        command = [
            sys.executable,
            "-u",
            "-B",
            str(trainer),
            "--product", product,
            "--data", f"models/{product}/seg_dataset/data.yaml",
            "--project", f"models/{product}/seg_train_logs",
            "--name", "train_real_mask",
            "--export-dir", f"models/{product}/seg_weights",
            "--epochs", str(args.epochs),
            "--imgsz", str(args.imgsz),
            "--batch", str(args.batch),
            "--device", args.device,
            "--workers", str(args.workers),
            "--overwrite",
        ]
        print("\nRUN:", " ".join(command), flush=True)
        result = subprocess.run(command, cwd=project_root)
        if result.returncode != 0:
            raise SystemExit(f"Train {product} thất bại với exit code {result.returncode}")


if __name__ == "__main__":
    main()
