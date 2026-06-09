#!/usr/bin/env python3
"""
Connected Intelligent Vehicle Platform — YOLO Object Detection Script
-----------------------------------------------------------------------
Usage (after venv is set up):
    python run_detection.py --video <path_to_video> --model <model_name>

Model choices: yolo11n, yolo12n, yolo26n
"""

import argparse
import sys
import os
import subprocess
import json
import time
from pathlib import Path

# ─────────────────────────────────────────────
# 0.  Bootstrap: create venv + install deps
# ─────────────────────────────────────────────
VENV_DIR = Path(__file__).resolve().parent / "venv"
REQUIREMENTS = [
    "ultralytics>=8.3.0",
    "torch",
    "torchvision",
    "torchaudio",
    "opencv-python",
    "nvidia-ml-py3",   # pynvml — GPU memory via NVML
]

def _in_venv() -> bool:
    """Return True when we are already running inside our venv."""
    return str(VENV_DIR) in sys.executable

def bootstrap():
    """Create the venv and re-launch the script inside it."""
    python = sys.executable

    if not VENV_DIR.exists():
        print(f"[setup] Creating virtual environment at {VENV_DIR} …")
        subprocess.check_call([python, "-m", "venv", str(VENV_DIR)])

    venv_python = VENV_DIR / "bin" / "python"
    if not venv_python.exists():                          # Windows WSL fallback
        venv_python = VENV_DIR / "Scripts" / "python.exe"

    print("[setup] Installing / verifying dependencies …")
    subprocess.check_call(
        [str(venv_python), "-m", "pip", "install", "--quiet", "--upgrade", "pip"]
    )
    subprocess.check_call(
        [str(venv_python), "-m", "pip", "install", "--quiet"] + REQUIREMENTS
    )

    print("[setup] Re-launching inside venv …\n")
    os.execv(str(venv_python), [str(venv_python)] + sys.argv)


if not _in_venv():
    bootstrap()
    sys.exit(0)   # never reached — execv replaces the process

# ─────────────────────────────────────────────
# 1.  Normal imports (inside venv)
# ─────────────────────────────────────────────
import cv2
import torch
from ultralytics import YOLO

try:
    import pynvml
    pynvml.nvmlInit()
    NVML_OK = True
except Exception:
    NVML_OK = False

# ─────────────────────────────────────────────
# 2.  CLI
# ─────────────────────────────────────────────
MODELS = ["yolo11n", "yolo12n", "yolo26n"]

def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLO object detection for the Connected Intelligent Vehicle Platform"
    )
    parser.add_argument(
        "--model", "-m",
        choices=MODELS,
        help="YOLO model to use (will be downloaded automatically if absent).",
    )
    parser.add_argument(
        "--video", "-v",
        required=True,
        help="Path to the input video file.",
    )
    parser.add_argument(
        "--conf", "-c",
        type=float,
        default=0.25,
        help="Detection confidence threshold (default: 0.25).",
    )
    return parser.parse_args()


def choose_model_interactive() -> str:
    print("\n┌─────────────────────────────────────┐")
    print("│   Select a YOLO model to use:        │")
    for i, m in enumerate(MODELS, 1):
        print(f"│   [{i}] {m:<30}│")
    print("└─────────────────────────────────────┘")
    while True:
        raw = input("Enter choice (1/2/3): ").strip()
        if raw in {"1", "2", "3"}:
            return MODELS[int(raw) - 1]
        print("  Invalid choice — please enter 1, 2, or 3.")


# ─────────────────────────────────────────────
# 3.  GPU helpers
# ─────────────────────────────────────────────
def get_gpu_memory_mb() -> float:
    """Return used GPU memory in MB for device 0, or -1 if unavailable."""
    if not NVML_OK:
        return -1.0
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return info.used / (1024 ** 2)
    except Exception:
        return -1.0


# ─────────────────────────────────────────────
# 4.  Core detection loop
# ─────────────────────────────────────────────
def run(video_path: str, model_name: str, conf: float):
    # ── paths ──────────────────────────────────
    base        = Path(video_path).stem
    out_dir     = Path(video_path).parent
    video_out   = out_dir / f"{base}_{model_name}_detected.mp4"
    json_out    = out_dir / f"{base}_{model_name}_detections.json"
    analytics_out = out_dir / f"{base}_{model_name}_analytics.txt"

    # ── device ─────────────────────────────────
    if not torch.cuda.is_available():
        print("[WARNING] CUDA not available — falling back to CPU.")
        device = "cpu"
    else:
        device = "cuda:0"
        print(f"[info] Using GPU: {torch.cuda.get_device_name(0)}")

    # ── model ──────────────────────────────────
    model_file = f"{model_name}.pt"
    print(f"[info] Loading model '{model_file}' (auto-download if needed) …")
    model = YOLO(model_file)
    model.to(device)

    # ── video I/O ──────────────────────────────
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open video: {video_path}")

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_out), fourcc, src_fps, (width, height))

    # ── per-frame accumulators ──────────────────
    all_detections: list = []          # one entry per frame
    frame_latencies: list = []         # ms
    frame_fps: list = []               # instantaneous FPS
    gpu_mem_samples: list = []         # MB

    print(f"[info] Processing '{video_path}' ({total_frames} frames) …\n")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()

        results = model.predict(
            source=frame,
            conf=conf,
            device=device,
            verbose=False,
        )

        t1 = time.perf_counter()

        # ── latency / FPS ───────────────────────
        latency_ms = (t1 - t0) * 1000.0
        inst_fps   = 1000.0 / latency_ms if latency_ms > 0 else 0.0
        gpu_mem    = get_gpu_memory_mb()

        frame_latencies.append(latency_ms)
        frame_fps.append(inst_fps)
        if gpu_mem >= 0:
            gpu_mem_samples.append(gpu_mem)

        # ── parse detections ────────────────────
        frame_dets = []
        result = results[0]
        annotated = result.plot()   # draws boxes on a copy of the frame

        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                frame_dets.append({
                    "class_id":   int(box.cls[0]),
                    "class_name": model.names[int(box.cls[0])],
                    "confidence": round(float(box.conf[0]), 4),
                    "bbox_xyxy":  [round(x1, 1), round(y1, 1),
                                   round(x2, 1), round(y2, 1)],
                })

        all_detections.append({
            "frame": frame_idx,
            "timestamp_sec": round(frame_idx / src_fps, 4),
            "latency_ms": round(latency_ms, 3),
            "detections": frame_dets,
        })

        writer.write(annotated)

        # ── progress ────────────────────────────
        if frame_idx % 50 == 0:
            pct = (frame_idx / total_frames * 100) if total_frames > 0 else 0
            print(f"  frame {frame_idx:>6} / {total_frames}  "
                  f"({pct:5.1f}%)  "
                  f"lat={latency_ms:6.1f} ms  "
                  f"fps={inst_fps:5.1f}  "
                  f"gpu_mem={gpu_mem:.0f} MB")

        frame_idx += 1

    cap.release()
    writer.release()

    # ─────────────────────────────────────────────
    # 5.  Write JSON
    # ─────────────────────────────────────────────
    with open(json_out, "w") as f:
        json.dump(
            {
                "model": model_name,
                "video": str(video_path),
                "conf_threshold": conf,
                "total_frames": frame_idx,
                "frames": all_detections,
            },
            f,
            indent=2,
        )
    print(f"\n[output] Detections JSON → {json_out}")

    # ─────────────────────────────────────────────
    # 6.  Write Analytics .txt
    # ─────────────────────────────────────────────
    def _stats(values: list, label: str) -> str:
        if not values:
            return f"  {label}: N/A\n"
        mn  = min(values)
        mx  = max(values)
        avg = sum(values) / len(values)
        return (
            f"  {label}:\n"
            f"    min : {mn:.3f}\n"
            f"    max : {mx:.3f}\n"
            f"    avg : {avg:.3f}\n"
        )

    total_time_s = sum(frame_latencies) / 1000.0
    overall_fps  = frame_idx / total_time_s if total_time_s > 0 else 0.0

    with open(analytics_out, "w") as f:
        f.write("=" * 52 + "\n")
        f.write("  DETECTION ANALYTICS REPORT\n")
        f.write("=" * 52 + "\n\n")

        f.write(f"  Model           : {model_name}\n")
        f.write(f"  Input video     : {video_path}\n")
        f.write(f"  Output video    : {video_out}\n")
        f.write(f"  Device          : {device}\n")
        f.write(f"  Conf threshold  : {conf}\n")
        f.write(f"  Total frames    : {frame_idx}\n")
        f.write(f"  Total infer time: {total_time_s:.2f} s\n")
        f.write(f"  Overall FPS     : {overall_fps:.2f}\n\n")

        f.write("── Per-frame FPS ──────────────────────────\n")
        f.write(_stats(frame_fps, "FPS (instantaneous)"))

        f.write("\n── Inference Latency (ms) ─────────────────\n")
        f.write(_stats(frame_latencies, "Latency (ms)"))

        if gpu_mem_samples:
            f.write("\n── GPU Memory Consumption (MB) ────────────\n")
            f.write(_stats(gpu_mem_samples, "GPU Memory (MB)"))
        else:
            f.write("\n── GPU Memory Consumption ─────────────────\n")
            f.write("  GPU memory tracking unavailable (pynvml not initialised).\n")

        f.write("\n" + "=" * 52 + "\n")

    print(f"[output] Analytics TXT  → {analytics_out}")
    print(f"[output] Annotated video→ {video_out}")
    print("\n[done] All outputs written successfully.")


# ─────────────────────────────────────────────
# 7.  Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()

    model_choice = args.model if args.model else choose_model_interactive()

    run(
        video_path=args.video,
        model_name=model_choice,
        conf=args.conf,
    )
    