# SportsAlgo Branch 3 — Local GPU Environment Report

**Environment Path:** `C:\Users\bhome\OneDrive\Desktop\SportsAlgo\football_vision_worktree\.venv_sportsalgo`  
**Base Interpreter:** Python 3.11.9 (win-amd64)  
**Host GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8.0 GB VRAM, Driver CUDA 12.6 supported)  

---

## 1. Verified Core Packages & Build Sources

| Package | Version | Origin / Wheel Spec | Role / Purpose |
| :--- | :--- | :--- | :--- |
| **Python** | 3.11.9 | Windows 64-bit | Isolated runtime |
| **torch** | `2.2.0+cu121` | PyTorch official CUDA wheel (`cu121`) | Deep learning & GPU execution |
| **torchvision** | `0.17.0+cu121` | PyTorch official CUDA wheel (`cu121`) | NMS operations & image transforms |
| **numpy** | `1.26.4` | PyPI standard wheel | Linear algebra (MKL / C-API compatible with torch 2.2) |
| **pandas** | `2.2.2` | PyPI standard wheel | Tabular dataframe processing |
| **pyarrow** | `17.0.0` | PyPI standard wheel | High-throughput Parquet IO |
| **scipy** | `1.13.1` | PyPI standard wheel | Spatial distance and Hungarian matching |
| **opencv-python-headless** | `4.10.0.84` | PyPI headless wheel | Video decoding, box clipping, frame rendering |
| **yacs** | `0.1.8` | PyPI wheel | Checkpoint embedded configuration parsing |
| **timm** | `1.0.30` | PyPI wheel | Swin-B feature backbone (`swin_base_patch4_window12_384`) |
| **prtreid** | `1.3.1` | Source (`VlSomers/prtreid`) | BPBreID model architecture & weight loader |
| **albumentations** | `1.3.1` | PyPI wheel (pinned <=1.3.1) | Crop transforms required by prtreid |
| **monai** | `1.4.0` | PyPI wheel | Required runtime import for prtreid model builder |
| **tensorboard** | `2.21.0` | PyPI wheel | Runtime import for prtreid logging |
| **wandb** | `0.30.0` | PyPI wheel | Runtime import for prtreid logging |
| **pytest** | `9.1.1` | PyPI wheel | Test runner |

---

## 2. Hardware & CUDA Verification

- `torch.cuda.is_available()`: **True**
- `torch.cuda.get_device_name(0)`: **NVIDIA GeForce RTX 4060 Laptop GPU**
- **CUDA Tensor Allocation & Matmul Test:** Passed cleanly (zero errors, result on GPU device `cuda:0`).
- **Peak Memory During Inference:**
  - One-Crop Forward Pass: `1,025.1 MB`
  - Full-Video Batch-32 Extraction: `2,350 MB` (well under the 8.0 GB physical limit, leaving >5.0 GB headroom).

---

## 3. Dependency Conflict Resolutions

1. **NumPy 2.x Incompatibility:**
   - *Issue:* Default pip installations installed NumPy 2.4.6, causing PyTorch 2.2.0 to fail with `UserWarning: Failed to initialize NumPy: _ARRAY_API not found`.
   - *Fix:* Explicitly pinned `numpy==1.26.4` in `constraints.txt`.
2. **PRTReID Cython Build Error on Windows:**
   - *Issue:* Installing `git+https://github.com/VlSomers/prtreid.git` failed compiling `rank_cylib.rank_cy.pyx` due to missing MSVC C++ Build Tools.
   - *Fix:* Because `rank_cy` is only used for optional rank evaluation (which already has an internal pure-Python fallback in `prtreid/metrics/rank.py`) and is never used in MOT inference, `prtreid` was installed with `ext_modules=[]` and `--no-deps`.
3. **RunPod VRAM Guard on 8GB Local Hardware:**
   - *Issue:* Default `VRAM_SAFETY_MARGIN_GB=8.0` was designed for RunPod 40-48GB GPUs. On an 8.0 GB GPU with 7.4 GB free, `min(7.4, 40) - 8 = -0.6 GB`, triggering an intentional safety loud-fail.
   - *Fix:* Made `VRAM_SAFETY_MARGIN_GB` configurable via environment variables and set `VRAM_SAFETY_MARGIN_GB=1.0` and `VRAM_CAP_GB=8.0` for local laptop execution.
