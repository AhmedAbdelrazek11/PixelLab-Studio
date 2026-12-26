# PixelLab Studio

**By:** Ahmed Abdelrazek Elsayed

A simple web app for Digital Image Processing built with **FastAPI (Python)** and **HTML / CSS / JS**.

Upload an image (JPG/PNG), pick the effect you want, adjust the sliders live, and download the result. All image processing algorithms are written **from scratch using NumPy** (no OpenCV or SciPy filter functions).

---

## Quick Start

1. **Activate virtual environment & install dependencies** (if not already installed):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Run the FastAPI server**:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000
   ```

3. **Open in browser**:
   Visit `http://127.0.0.1:8000`

---

## Main Features

- **Basic & Light:** Grayscale, Binary Threshold, Brightness, Contrast Stretching, Histogram Equalization, Gamma Correction
- **Noise & Blur:** Median Filter, Average Filter, Gaussian & Butterworth Low-Pass (FFT), plus Add Noise (Salt & Pepper / Gaussian)
- **Edges & Sharpen:** Sobel, Laplacian, Butterworth High-Pass Sharpening
- **Frequency Filters:** Ideal & Gaussian Low-Pass / High-Pass
- **Segmentation:** Edge-based + Hole Filling, KNN Color Segmentation
- **Extras:** Live sliders, Filter Pipeline (chain multiple filters), Hold to Compare Original, and Download