# Forge Upscaler — Test Results

**Date:** 2026-02-16  
**Tester:** Automated sub-agent  
**Test Video:** YouTube clip (854×480 @ 23.98fps, 11s, 262 frames, h264+aac)  
**Forge:** hephaestus (AMD Threadripper PRO 3955WX, 128GB RAM)  
**GPUs:** 2×RTX 4090 (24GB) + 1×RTX 5090 (32GB)  
**Conda Env:** `main` (Python 3.11.9, PyTorch 2.3.1, CUDA 12.1)

---

## ✅ What Works

### 1. Full Pipeline — End-to-End ✅
The **complete CLI pipeline** works from video input to upscaled video output:
```
forge-upscale input.mp4 -o output.mp4 --model realesrgan --scale 2 --quality fast --preview 3 --gpu 0
```
- Input: 854×480 (480p) → Output: 1708×960 (960p/2x) with audio preserved
- 71 frames processed in 33 seconds (1.9 fps on RTX 4090)
- Audio correctly extracted and muxed back into output

### 2. Real-ESRGAN Backend ✅
- **Model loading:** RealESRGAN_x4plus.pth (64MB) loads in ~1.5s on GPU 0
- **4× upscaling:** 480p (854×480) → near-4K (3416×1920) — works perfectly
- **2× upscaling:** 480p (854×480) → 960p (1708×960) — works via 4x upscale + Lanczos downscale
- **Tiling:** 512px tile mode works, 2 tiles per frame for 480p input
- **VRAM:** Only ~72 MiB allocated, ~2920 MiB reserved — very lightweight
- **Speed:** ~2 fps at 4x, ~1.9 fps at 2x (single RTX 4090)

### 3. Video Pipeline ✅
- `probe_video()` — correct metadata extraction (resolution, fps, duration, codec, audio detection)
- `decode_frames()` — FFmpeg raw RGB pipe decode works flawlessly
- `encode_video()` — FFmpeg H.264/H.265 encoding works (after pipe fix)
- `extract_audio()` — lossless audio extraction works
- `mux_audio()` — audio re-muxing works correctly

### 4. Chunking System ✅
- `ChunkPlan.from_video()` — correct chunk planning with overlap
- `JobState` — checkpoint/resume serialization works
- `blend_overlap()` — temporal blending logic correct

### 5. GPU Utilities ✅
- All 3 GPUs correctly discovered (with compat fix for PyTorch attribute naming)
- VRAM monitoring works
- Frame distribution (round-robin and weighted) works
- Note: RTX 5090 (SM 12.0) shows a warning with PyTorch 2.3.1 (needs ≥2.6 for Blackwell)

### 6. Config System ✅
- Model registry (5 models), encoding presets (4 presets), CLI argument parsing all work
- Model shorthand resolution (e.g., `realesrgan` → `realesrgan-x4plus`) works

### 7. CLI Interface ✅
- All options parse correctly
- Rich formatted output (banner, tables, progress bars) renders properly
- `--preview` flag correctly limits frame count
- `--version` shows 0.1.0

### 8. Test Suite ✅
- **24/26 tests pass** (2 skipped due to missing opencv on macOS — expected)
- Tests cover: config, encoding presets, chunking, job state, overlap blending, GPU utils, preprocessing, video info

---

## 🔧 Bugs Fixed During Testing

### Bug 1: `torchvision.transforms.functional_tensor` import error
- **Root cause:** `basicsr` 1.4.2 imports `torchvision.transforms.functional_tensor` which was removed in `torchvision ≥ 0.18`
- **Fix:** Added compatibility shim in `realesrgan.py` that redirects the missing module to `torchvision.transforms.functional`
- **Status:** Fixed ✅

### Bug 2: `total_mem` vs `total_memory` attribute error
- **Root cause:** PyTorch <2.4 uses `total_mem`, ≥2.4 uses `total_memory` for CUDA device properties
- **Fix:** Used `getattr()` with fallback in `gpu.py`
- **Status:** Fixed ✅

### Bug 3: `encode_video()` pipe deadlock
- **Root cause:** Manual `stdin.write()` + `stdin.close()` followed by `communicate()` caused "flush of closed file" error for large payloads
- **Fix:** Replaced with `communicate(input=data)` which handles buffering internally
- **Status:** Fixed ✅

---

## ⚠️ Known Limitations

### 1. RTX 5090 Not Usable (PyTorch Version)
- PyTorch 2.3.1 doesn't support SM 12.0 (Blackwell architecture)
- **Fix:** Upgrade to PyTorch ≥ 2.6 for RTX 5090 support
- RTX 4090s (SM 8.9) work perfectly

### 2. SeedVR2 & FlashVSR Not Tested
- These backends require specific model weight downloads (multi-GB) and additional dependencies (`flash-attn`, `accelerate`, `diffusers`, `transformers`)
- The code structure and imports look correct but haven't been validated with actual inference
- **Next step:** Download SeedVR2-7B weights and test on forge

### 3. Multi-GPU Not Tested
- Frame distribution logic works in unit tests
- Actual multi-GPU inference with Real-ESRGAN hasn't been tested (each frame goes to same GPU)
- SeedVR2 supports `model_parallel` which would benefit from multi-GPU — untested

### 4. Long Video Processing
- Full 11s video not tested end-to-end (used 3s preview)
- Memory usage with 262+ frames in `np.concatenate(all_upscaled)` could be an issue for long videos (hour+ content)
- Chunked write-to-disk would be more memory-efficient

### 5. opencv Missing on macOS
- System Python 3.9.6 on macOS doesn't have `opencv-python-headless`
- Preprocessing (bilateral/nlmeans denoise) skipped on macOS
- **Fix:** `pip install opencv-python-headless`

---

## 📊 Performance Benchmarks

| Metric | Value |
|--------|-------|
| Model Load Time | 1.5s |
| 4× Upscale (480p→1920p) | ~2.0 fps (RTX 4090) |
| 2× Upscale (480p→960p) | ~1.9 fps (RTX 4090) |
| VRAM Usage | ~72 MiB allocated / ~2920 MiB reserved |
| Encoding (H.264, fast preset) | ~0.5s for 71 frames |
| Full CLI Pipeline (3s preview) | 33s total |

---

## 🖼️ Before/After Comparison

| | File | Resolution | Size |
|---|------|-----------|------|
| **Before** | `frame_before_480p.png` | 854×480 | 172 KB |
| **After (2×)** | `frame_after_1080p.png` | 1708×960 | 796 KB |
| **After (4×)** | `frame_after_1920p.png` | 3416×1920 | 2,665 KB |

Visual quality assessment:
- Text/titles: Sharper edges, cleaner glow effects
- Earth surface: Cloud formations and city lights more discernible
- Stars: More distinct points vs blurry smudges
- Atmosphere: Smoother gradients without banding
- Overall: Solid upscale, noticeably better than stretched 480p

---

## 🎯 Recommendations

1. **Upgrade PyTorch to ≥2.6** to unlock RTX 5090 (32GB VRAM = biggest single GPU)
2. **Download SeedVR2-7B weights** for the gold-standard diffusion upscaler test
3. **Add streaming encode** — write chunks to disk instead of concatenating all in RAM for long videos
4. **Suppress tile progress spam** — the "Tile 1/2, Tile 2/2" output per frame clutters the console
5. **Add `--dry-run` flag** to show what would happen without actually processing
6. **Consider creating a dedicated conda env** for forge-upscaler with pinned dependencies
