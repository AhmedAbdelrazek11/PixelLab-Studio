import base64
import io
from typing import Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_PREVIEW_DIM = 1024


# Validates that the uploaded file is a JPG or PNG image.
def validate_image_filename_and_type(filename: str | None, content_type: str | None) -> None:
    if content_type and content_type.lower() not in ALLOWED_CONTENT_TYPES:
        if content_type.lower() != "application/octet-stream":
            raise ValueError(
                f"Unsupported file type '{content_type}'. Only JPG and PNG images are accepted."
            )

    if filename:
        lower = filename.lower()
        if not any(lower.endswith(ext) for ext in ALLOWED_EXTENSIONS):
            raise ValueError(
                f"Unsupported file extension for '{filename}'. Only .jpg, .jpeg, and .png are accepted."
            )


# Downscales an image using nearest-neighbor NumPy indexing.
def _downscale_nearest_numpy(image: np.ndarray, max_dim: int) -> Tuple[np.ndarray, bool]:
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return image, False

    scale = max_dim / float(longest)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))

    row_idx = np.linspace(0, h - 1, new_h).astype(np.int64)
    col_idx = np.linspace(0, w - 1, new_w).astype(np.int64)

    if image.ndim == 2:
        return image[np.ix_(row_idx, col_idx)], True
    return image[row_idx[:, None], col_idx[None, :], :], True


# Decodes JPG/PNG bytes into a uint8 NumPy array and optionally caps dimensions.
def decode_image_bytes(
    data: bytes,
    max_dim: int | None = MAX_PREVIEW_DIM,
) -> Tuple[np.ndarray, bool]:
    if not data:
        raise ValueError("Uploaded image file is empty.")

    try:
        with Image.open(io.BytesIO(data)) as pil_img:
            if pil_img.format not in {"JPEG", "PNG"}:
                raise ValueError(
                    f"Unsupported image format '{pil_img.format}'. Only JPG and PNG are allowed."
                )

            if pil_img.mode == "L":
                arr = np.asarray(pil_img, dtype=np.uint8)
            else:
                arr = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    except UnidentifiedImageError as exc:
        raise ValueError("Could not decode image. Please upload a valid JPG or PNG file.") from exc

    was_resized = False
    if max_dim is not None and max_dim > 0:
        arr, was_resized = _downscale_nearest_numpy(arr, max_dim)

    return arr, was_resized


# Encodes a NumPy image array as a base64 PNG data URL.
def encode_image_to_png_base64(image: np.ndarray) -> str:
    arr = np.clip(image, 0, 255).astype(np.uint8, copy=False)
    mode = "L" if arr.ndim == 2 else "RGB"
    pil_img = Image.fromarray(arr, mode=mode)

    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    b64 = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


# Returns image width, height, channels, and color mode.
def image_metadata(image: np.ndarray) -> dict:
    h, w = int(image.shape[0]), int(image.shape[1])
    channels = 1 if image.ndim == 2 else int(image.shape[2])
    mode = "Grayscale" if channels == 1 else "RGB"
    return {
        "width": w,
        "height": h,
        "channels": channels,
        "mode": mode,
    }


# Generates a synthetic RGB test image for quick filter demos.
def generate_sample_image(width: int = 512, height: int = 384) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    img = np.zeros((height, width, 3), dtype=np.float64)

    img[:, :, 0] = 215 - 60 * (y / height) + 20 * (x / width)
    img[:, :, 1] = 210 - 55 * (y / height) - 10 * (x / width)
    img[:, :, 2] = 200 - 40 * (y / height) - 25 * (x / width)

    cx1, cy1, r1 = width * 0.30, height * 0.48, min(width, height) * 0.24
    dist1 = np.sqrt((x - cx1) ** 2 + (y - cy1) ** 2)
    mask1 = dist1 <= r1
    shade1 = np.clip(1.0 - ((x - (cx1 - r1 * 0.35)) ** 2 + (y - (cy1 - r1 * 0.35)) ** 2) / (2.2 * r1 ** 2), 0.15, 1.0)
    img[mask1, 0] = 25 * shade1[mask1]
    img[mask1, 1] = 148 * shade1[mask1]
    img[mask1, 2] = 138 * shade1[mask1]

    x0, x1 = int(width * 0.56), int(width * 0.86)
    y0, y1 = int(height * 0.18), int(height * 0.52)
    img[y0:y1, x0:x1, 0] = 205
    img[y0:y1, x0:x1, 1] = 95
    img[y0:y1, x0:x1, 2] = 68

    cx2, cy2, r2 = width * 0.71, height * 0.35, min(width, height) * 0.08
    mask2 = (x - cx2) ** 2 + (y - cy2) ** 2 <= r2 ** 2
    img[mask2] = [245, 240, 228]

    sx0, sx1 = int(width * 0.52), int(width * 0.90)
    sy0, sy1 = int(height * 0.62), int(height * 0.86)
    img[sy0:sy1, sx0:sx1] = [38, 42, 48]
    stripes = (np.sin(x[sy0:sy1, sx0:sx1] * 0.55) > 0).astype(np.float64)
    img[sy0 + 10:sy1 - 10, sx0 + 10:sx1 - 10, 0] = 40 + 185 * stripes[10:-10, 10:-10]
    img[sy0 + 10:sy1 - 10, sx0 + 10:sx1 - 10, 1] = 44 + 180 * stripes[10:-10, 10:-10]
    img[sy0 + 10:sy1 - 10, sx0 + 10:sx1 - 10, 2] = 50 + 170 * stripes[10:-10, 10:-10]

    dx, dy = np.abs(x - width * 0.24), np.abs(y - height * 0.80)
    mask3 = (dx + dy) <= min(width, height) * 0.11
    img[mask3] = [224, 168, 52]

    return np.clip(np.round(img), 0, 255).astype(np.uint8)
