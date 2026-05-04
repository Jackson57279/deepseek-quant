#!/usr/bin/env python3
"""
DeepSeek-V4-Flash GGUF Quantization Script
Quantizes to 1-bit, 2-bit, and 4-bit for minimal storage size.

NOTE: llama-quantize is CPU-bound. GPU is auto-detected for inference builds,
but quantization itself runs on CPU threads. This script will use ALL available
CPU cores to maximize speed.

Estimated time for 158B params (334GB source):
  Download : 1-4 hours (depends on internet)
  1-bit    : 2-4 hours
  2-bit    : 2-4 hours
  4-bit    : 3-5 hours
  Total    : ~8-17 hours

Usage:
    uv run quantize_deepseek.py [--model-id MODEL_ID] [--output-dir OUTPUT_DIR]
"""

import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path


def run(cmd: list[str], cwd: str | None = None, env: dict | None = None) -> None:
    print(f"\n[exec] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})}, check=True)


def has_cuda() -> bool:
    """Check if NVIDIA CUDA is available."""
    return shutil.which("nvcc") is not None or Path("/usr/local/cuda").exists()


def detect_gpus() -> int:
    """Detect number of CUDA GPUs."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            return len([l for l in result.stdout.strip().split("\n") if l.strip()])
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return 0


def ensure_llama_quantize() -> Path:
    """Ensure llama-quantize binary is available. Builds from source with CUDA if detected."""
    system = platform.system().lower()
    machine = platform.machine().lower()
    vendor_dir = Path(__file__).parent / "vendor"
    vendor_dir.mkdir(exist_ok=True)
    binary_name = "llama-quantize.exe" if system == "windows" else "llama-quantize"
    local_binary = vendor_dir / binary_name

    if local_binary.exists():
        return local_binary

    cuda_available = has_cuda()
    gpu_count = detect_gpus()
    print(f"CUDA detected: {cuda_available} ({gpu_count} GPU(s))")

    if cuda_available and system == "linux" and shutil.which("cmake"):
        print("Building llama.cpp from source with CUDA support...")
        # Clone and build with CUDA
        llama_dir = vendor_dir / "llama.cpp"
        if not llama_dir.exists():
            run(["git", "clone", "--depth", "1", "https://github.com/ggerganov/llama.cpp.git", str(llama_dir)])
        build_dir = llama_dir / "build"
        build_dir.mkdir(exist_ok=True)
        run(
            ["cmake", "..", "-DLLAMA_CUDA=ON", "-DCMAKE_BUILD_TYPE=Release"],
            cwd=str(build_dir)
        )
        run(["cmake", "--build", ".", "--parallel", "-j", str(os.cpu_count() or 4)], cwd=str(build_dir))
        built = build_dir / "bin" / binary_name
        if built.exists():
            shutil.copy2(str(built), str(local_binary))
            os.chmod(local_binary, 0o755)
            print(f"Built with CUDA -> {local_binary}")
            return local_binary

    print("Downloading prebuilt llama.cpp release (CPU)...")
    tag = "b3407"
    if system == "darwin":
        asset = f"llama-{tag}-bin-macos-arm64.zip" if "arm" in machine else f"llama-{tag}-bin-macos-x64.zip"
    elif system == "linux":
        asset = f"llama-{tag}-bin-ubuntu-arm64.zip" if ("arm" in machine or "aarch64" in machine) else f"llama-{tag}-bin-ubuntu-x64.zip"
    elif system == "windows":
        asset = f"llama-{tag}-bin-win-avx2-x64.zip"
    else:
        raise RuntimeError(f"Unsupported platform: {system} {machine}")

    url = f"https://github.com/ggerganov/llama.cpp/releases/download/{tag}/{asset}"
    archive_path = vendor_dir / asset
    print(f"Downloading {url} ...")
    urllib.request.urlretrieve(url, archive_path)

    with zipfile.ZipFile(archive_path, "r") as z:
        z.extractall(vendor_dir)

    for p in vendor_dir.rglob(binary_name):
        if p != local_binary:
            shutil.move(str(p), str(local_binary))
        break
    else:
        raise FileNotFoundError(f"Could not find {binary_name} in downloaded archive.")

    if system != "windows":
        os.chmod(local_binary, 0o755)

    print(f"Installed llama-quantize -> {local_binary}")
    return local_binary


def download_model(model_id: str, output_dir: Path) -> Path:
    """Download the GGUF model from Hugging Face."""
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError:
        print("huggingface_hub not installed. Installing...")
        run([sys.executable, "-m", "pip", "install", "huggingface_hub"])
        from huggingface_hub import hf_hub_download, list_repo_files

    print(f"\nFetching files for {model_id} ...")
    files = list_repo_files(model_id, repo_type="model")
    gguf_files = [f for f in files if f.endswith(".gguf")]

    if not gguf_files:
        raise RuntimeError(f"No .gguf files found in {model_id}")

    gguf_files.sort()
    target_file = gguf_files[0]
    print(f"Selected: {target_file}")

    local_path = hf_hub_download(
        repo_id=model_id,
        filename=target_file,
        local_dir=str(output_dir / "source"),
        local_dir_use_symlinks=False,
    )
    return Path(local_path)


def quantize(quantize_bin: Path, input_path: Path, output_path: Path, qtype: str) -> None:
    """Run llama-quantize with max threads."""
    threads = os.cpu_count() or 4
    print(f"\nQuantizing to {qtype} using {threads} threads...")
    print(f"  Input : {input_path}")
    print(f"  Output: {output_path}")

    start = time.time()
    run([str(quantize_bin), str(input_path), str(output_path), qtype, str(threads)])
    elapsed = time.time() - start

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"  Size  : {size_mb:.1f} MB ({size_mb/1024:.2f} GB)")
    print(f"  Time  : {elapsed/60:.1f} minutes")


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize DeepSeek-V4-Flash GGUF to 1/2/4-bit")
    parser.add_argument("--model-id", default="tecaprovn/deepseek-v4-flash-gguf", help="HF model ID")
    parser.add_argument("--output-dir", default="./quantized", help="Where to store outputs")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("DeepSeek-V4-Flash GGUF Quantization")
    print("=" * 60)
    print(f"CPUs : {os.cpu_count()} threads")
    print(f"GPUs : {detect_gpus()} CUDA device(s)")
    print("NOTE : Quantization is CPU-bound. GPU is used for inference only.")
    print("=" * 60)

    quantize_bin = ensure_llama_quantize()
    source_path = download_model(args.model_id, out_dir)
    src_size_gb = source_path.stat().st_size / (1024 ** 3)
    print(f"\nSource model: {source_path}")
    print(f"Source size : {src_size_gb:.2f} GB")

    presets = [
        ("IQ1_M", "1bit"),
        ("Q2_K", "2bit"),
        ("Q4_K_M", "4bit"),
    ]

    total_start = time.time()
    for qtype, label in presets:
        output_file = out_dir / f"deepseek-v4-flash-{label}-{qtype}.gguf"
        quantize(quantize_bin, source_path, output_file, qtype)

    total_elapsed = (time.time() - total_start) / 3600
    print(f"\nAll quantizations complete! Total time: {total_elapsed:.1f} hours")


if __name__ == "__main__":
    main()
