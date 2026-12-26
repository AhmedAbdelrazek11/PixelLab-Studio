import json
import time
from pathlib import Path
from typing import Any, Tuple

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .algorithms import (
    add_gaussian_noise,
    add_salt_and_pepper_noise,
    adjust_brightness,
    average_filter,
    binary_threshold,
    butterworth_highpass_sharpen,
    butterworth_lowpass_filter,
    contrast_stretching,
    edge_based_segmentation,
    gamma_correction,
    gaussian_highpass_filter,
    gaussian_lowpass_filter,
    histogram_equalization,
    ideal_highpass_filter,
    ideal_lowpass_filter,
    knn_color_segmentation,
    laplacian_edge_detection,
    median_filter,
    rgb_to_grayscale,
    sobel_edge_detection,
)
from .utils import (
    MAX_PREVIEW_DIM,
    decode_image_bytes,
    encode_image_to_png_base64,
    generate_sample_image,
    image_metadata,
    validate_image_filename_and_type,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(
    title="PixelLab Studio — Digital Image Processing API",
    description="From-scratch NumPy Digital Image Processing backend with FastAPI.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Routes a goal name and parameters to the matching image processing function.
def _execute_goal(
    image: np.ndarray,
    goal: str,
    params: dict[str, Any],
) -> Tuple[np.ndarray, str]:
    g = goal.strip().lower()

    if g == "grayscale":
        return rgb_to_grayscale(image), "RGB → Grayscale (0.299R + 0.587G + 0.114B)"

    if g == "binary":
        threshold = int(params.get("threshold", 128))
        return binary_threshold(image, threshold=threshold), f"Binary Thresholding (T={threshold})"

    if g == "brightness":
        bias = float(params.get("bias", 0))
        sign = "+" if bias >= 0 else ""
        return adjust_brightness(image, bias=bias), f"Brightness Adjustment ({sign}{int(round(bias))})"

    if g == "contrast":
        method = str(params.get("method", "histogram_equalization")).lower()
        if method == "contrast_stretching":
            return contrast_stretching(image), "Min-Max Contrast Stretching"
        if method == "histogram_equalization":
            return histogram_equalization(image), "Histogram Equalization (CDF LUT)"
        raise ValueError(f"Unknown contrast method: '{method}'")

    if g == "gamma":
        gamma = float(params.get("gamma", 1.0))
        return gamma_correction(image, gamma=gamma), f"Gamma Correction (γ={gamma:.2f})"

    if g == "remove_noise":
        method = str(params.get("method", "median")).lower()
        k = int(params.get("kernel_size", 3))
        if method == "median":
            return median_filter(image, kernel_size=k), f"Median Filter ({k}×{k})"
        if method == "average":
            return average_filter(image, kernel_size=k), f"Average Filter ({k}×{k})"
        raise ValueError(f"Unknown noise removal method: '{method}'")

    if g == "blur":
        method = str(params.get("method", "average")).lower()
        if method == "average":
            k = int(params.get("kernel_size", 5))
            return average_filter(image, kernel_size=k), f"Average Spatial Blur ({k}×{k})"
        if method == "gaussian_lowpass":
            cutoff = float(params.get("cutoff", 40))
            return gaussian_lowpass_filter(image, cutoff=cutoff), f"Gaussian Low-Pass FFT (D0={int(round(cutoff))})"
        if method == "butterworth_lowpass":
            cutoff = float(params.get("cutoff", 40))
            order = int(params.get("order", 2))
            return (
                butterworth_lowpass_filter(image, cutoff=cutoff, order=order),
                f"Butterworth Low-Pass FFT (D0={int(round(cutoff))}, n={order})",
            )
        raise ValueError(f"Unknown blur method: '{method}'")

    if g == "edges":
        method = str(params.get("method", "sobel")).lower()
        if method == "sobel":
            return sobel_edge_detection(image), "Sobel Gradient Magnitude (Gx, Gy)"
        if method == "laplacian":
            conn = int(params.get("connectivity", 8))
            return laplacian_edge_detection(image, connectivity=conn), f"Laplacian 2nd Derivative ({conn}-conn)"
        raise ValueError(f"Unknown edge detection method: '{method}'")

    if g == "sharpen":
        cutoff = float(params.get("cutoff", 30))
        order = int(params.get("order", 2))
        strength = float(params.get("strength", 1.2))
        return (
            butterworth_highpass_sharpen(image, cutoff=cutoff, order=order, strength=strength),
            f"Butterworth High-Pass Sharpen (D0={int(round(cutoff))}, n={order})",
        )

    if g == "frequency":
        method = str(params.get("method", "gaussian_lowpass")).lower()
        cutoff = float(params.get("cutoff", 40))
        if method == "ideal_lowpass":
            return ideal_lowpass_filter(image, cutoff=cutoff), f"Ideal Low-Pass FFT (D0={int(round(cutoff))})"
        if method == "ideal_highpass":
            return ideal_highpass_filter(image, cutoff=cutoff), f"Ideal High-Pass FFT (D0={int(round(cutoff))})"
        if method == "gaussian_lowpass":
            return gaussian_lowpass_filter(image, cutoff=cutoff), f"Gaussian Low-Pass FFT (D0={int(round(cutoff))})"
        if method == "gaussian_highpass":
            return gaussian_highpass_filter(image, cutoff=cutoff), f"Gaussian High-Pass FFT (D0={int(round(cutoff))})"
        raise ValueError(f"Unknown frequency filter method: '{method}'")

    if g == "segmentation":
        method = str(params.get("method", "knn")).lower()
        if method == "edge_hole_fill":
            edge_threshold = int(params.get("edge_threshold", 45))
            return (
                edge_based_segmentation(image, edge_threshold=edge_threshold),
                f"Edge Segmentation + Hole Fill (T={edge_threshold})",
            )
        if method == "knn":
            k = int(params.get("k", 4))
            return knn_color_segmentation(image, k=k), f"KNN Color Segmentation (K={k})"
        raise ValueError(f"Unknown segmentation method: '{method}'")

    raise ValueError(f"Unknown processing goal: '{goal}'")


# Applies salt & pepper or Gaussian noise to an image.
def _execute_noise(
    image: np.ndarray,
    noise_type: str,
    intensity: float,
) -> Tuple[np.ndarray, str]:
    nt = noise_type.strip().lower()
    if nt in {"salt_pepper", "salt_and_pepper"}:
        amount = intensity / 100.0 if intensity > 0.5 else intensity
        pct = int(round(amount * 100))
        return add_salt_and_pepper_noise(image, amount=amount), f"Salt & Pepper Noise ({pct}%)"
    if nt == "gaussian":
        return add_gaussian_noise(image, sigma=intensity), f"Gaussian Noise (σ={intensity:.0f})"
    raise ValueError(f"Unknown noise type: '{noise_type}'. Expected 'salt_pepper' or 'gaussian'.")


# Parses a JSON form parameter or returns the default value.
def _parse_json_param(raw: str, default: Any) -> Any:
    if not raw or not raw.strip():
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc.msg}") from exc


# Returns API health status.
@app.get("/api/health")
async def health_check() -> dict:
    return {"status": "ok", "engine": "NumPy From-Scratch DIP"}


# Returns a built-in synthetic test image.
@app.get("/api/sample")
async def get_sample_image() -> dict:
    sample = generate_sample_image()
    meta = image_metadata(sample)
    return {
        "image": encode_image_to_png_base64(sample),
        "filename": "studio_sample.png",
        **meta,
    }


# Processes an uploaded image with a single goal and parameters.
@app.post("/api/process")
async def process_image(
    file: UploadFile = File(...),
    goal: str = Form(...),
    params: str = Form("{}"),
    cap_preview: bool = Form(True),
    preview_max_dim: int | None = Form(None),
) -> dict:
    try:
        validate_image_filename_and_type(file.filename, file.content_type)
        raw_bytes = await file.read()
        max_dim = (preview_max_dim or MAX_PREVIEW_DIM) if cap_preview else None
        img_arr, was_resized = decode_image_bytes(raw_bytes, max_dim=max_dim)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    parsed_params = _parse_json_param(params, {})
    if not isinstance(parsed_params, dict):
        raise HTTPException(status_code=400, detail="'params' must be a JSON object.")

    t0 = time.perf_counter()
    try:
        processed, algorithm_name = _execute_goal(img_arr, goal, parsed_params)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    meta = image_metadata(processed)
    return {
        "image": encode_image_to_png_base64(processed),
        "goal": goal,
        "algorithm": algorithm_name,
        "execution_time_ms": elapsed_ms,
        "was_resized": was_resized,
        **meta,
    }


# Adds synthetic noise to an uploaded image.
@app.post("/api/noise")
async def add_noise_endpoint(
    file: UploadFile = File(...),
    noise_type: str = Form("salt_pepper"),
    intensity: float = Form(5.0),
    cap_preview: bool = Form(True),
    preview_max_dim: int | None = Form(None),
) -> dict:
    try:
        validate_image_filename_and_type(file.filename, file.content_type)
        raw_bytes = await file.read()
        max_dim = (preview_max_dim or MAX_PREVIEW_DIM) if cap_preview else None
        img_arr, was_resized = decode_image_bytes(raw_bytes, max_dim=max_dim)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    t0 = time.perf_counter()
    try:
        noisy, algorithm_name = _execute_noise(img_arr, noise_type, intensity)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    meta = image_metadata(noisy)
    return {
        "image": encode_image_to_png_base64(noisy),
        "goal": "noise",
        "algorithm": algorithm_name,
        "execution_time_ms": elapsed_ms,
        "was_resized": was_resized,
        **meta,
    }


# Replays a sequence of processing steps from the original image.
@app.post("/api/pipeline")
async def run_pipeline(
    file: UploadFile = File(...),
    steps: str = Form("[]"),
    cap_preview: bool = Form(True),
    preview_max_dim: int | None = Form(None),
) -> dict:
    try:
        validate_image_filename_and_type(file.filename, file.content_type)
        raw_bytes = await file.read()
        max_dim = (preview_max_dim or MAX_PREVIEW_DIM) if cap_preview else None
        current, was_resized = decode_image_bytes(raw_bytes, max_dim=max_dim)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    parsed_steps = _parse_json_param(steps, [])
    if not isinstance(parsed_steps, list):
        raise HTTPException(status_code=400, detail="'steps' must be a JSON array.")

    t0 = time.perf_counter()
    executed_algorithms: list[str] = []
    try:
        for step in parsed_steps:
            step_type = str(step.get("type", "process")).lower()
            step_params = step.get("params", {}) or {}
            if step_type == "noise":
                current, alg_name = _execute_noise(
                    current,
                    noise_type=str(step_params.get("noise_type", "salt_pepper")),
                    intensity=float(step_params.get("intensity", 5.0)),
                )
            else:
                goal = str(step.get("goal", ""))
                current, alg_name = _execute_goal(current, goal, step_params)
            executed_algorithms.append(alg_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    meta = image_metadata(current)
    last_alg = executed_algorithms[-1] if executed_algorithms else "Original (Unmodified)"

    return {
        "image": encode_image_to_png_base64(current),
        "algorithm": last_alg,
        "algorithms": executed_algorithms,
        "execution_time_ms": elapsed_ms,
        "was_resized": was_resized,
        **meta,
    }


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# Serves the frontend index.html page.
@app.get("/")
async def serve_frontend() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))
