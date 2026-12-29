# 🎨 Qwen-Image-2.1 Studio for Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AadishY/Collab/blob/main/Qwen_Image_2_1.ipynb)
[![GitHub stars](https://img.shields.io/github/stars/AadishY/Collab?style=social)](https://github.com/AadishY/Collab)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

A comprehensive, production-ready **Qwen-Image-2.1** generative studio optimized for **Google Colab (Free T4 GPU compatible)**. Powered by a headless ComfyUI inference engine with dynamic WebSocket streaming, native DiT patch resolution alignment, self-healing memory management, and multi-LoRA chaining.

---

## 🚀 Quick Launch in Google Colab

Click the badge below to directly open the notebook in Google Colab:

<div align="center">

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AadishY/Collab/blob/main/Qwen_Image_2_1.ipynb)

</div>

> **Tip:** In Google Colab, go to `Runtime` ➔ `Change runtime type` ➔ Select `T4 GPU` (Standard Free Tier).

---

## 🆕 Qwen-Image-2.1 Studio v2

[![Open v2 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AadishY/Collab/blob/main/Qwen_Image_2_1_v2.ipynb)

The v2 notebook is an **image-editing and head-swap** workflow (no text-to-image cell). It is tuned for **Google Colab T4 (15 GB VRAM)** with `madebyollin/texture-fix-vae-for-qwen-image-2.1` (safe `--fp16-vae`, fixes 8px checkerboard artifacts and NaNs), `qwen3vl_8b_w4a8.safetensors` (~2.9 GB VRAM/RAM saved), native 64-channel latents, INT8 KV caching, `LoraLoaderModelOnly` for all verified presets, and full-resolution `VAEDecodeTiled` OOM recovery. The rest of this README describes the original notebook unless marked v2.

1. Run **1. Environment Setup, Drive Options & Model Synchronization** on a Colab GPU runtime. Toggle Drive storage, `use_texture_fix_vae`, and `use_w4a8_text_encoder` before running it. Optionally run **2. Preset LoRAs & Custom LoRA Downloader** to pre-download adapters.
2. Run **5. Multi-Image Editing** to edit one or more independent images sequentially (no reference image or face swap). Select multiple files or a ZIP in the upload dialog, or enter comma-separated image paths/URLs, a folder, or a local ZIP path. For multiple upload dialogs, enable `upload_in_multiple_dialogs`; cancel the next dialog when finished.
3. Set one prompt, negative prompt, LoRAs, dimensions, and sampler settings for the batch. Each image uses its own aspect ratio by default (32-pixel aligned). Fast mode overrides the selected dimension mode. A fixed seed is reused for all images; `-1` assigns a unique random seed per image.
4. Results are saved to `/content/output/` (or to your linked Drive output folder). Enable `create_batch_zip_download` to bundle results into a ZIP; opaque RGBA outputs are saved as compact RGB PNGs while real transparency is preserved. Failed inputs are reported while remaining images continue.
5. **6. Dedicated Head Swap** and **6B. Batch Head Swap** remain separate reference-image workflows. In 6B, `-1` gives each target a unique random seed; a fixed seed increments by one per target.

### Four LoRA slots and presets (v2)

Cells 5, 6, and 6B each provide **primary, secondary, tertiary, and quaternary** dropdowns showing friendly names (raw filenames are still accepted for compatibility). Set strength to `-1` (default) for the preset recommendation, `0` to disable, or a positive number to override. Duplicate adapters and stacking multiple Turbo LoRAs are rejected. Cell 6B inherits non-default settings from Cell 6 when enabled.

| Dropdown Label | File / Source | Default Strength / Settings |
| --- | --- | --- |
| `Anything2Real (HF)` | [WarmBloodAban/Qwen-Image-2.1-LoRAs](https://huggingface.co/WarmBloodAban/Qwen-Image-2.1-LoRAs) (`Qwen2.1_Anything2RealCharacters.safetensors`) | `0.8` |
| `AniVive (Anime to Photo)` | [RunningHubAI/rh-anivive-qwen21-lora](https://huggingface.co/RunningHubAI/rh-anivive-qwen21-lora) (`AniVive_Qwen21_v01.safetensors`, `152 MB`) | `0.85` (`0.7–1.0`); trigger `Transform the image to a realistic photo` (auto-fills starter prompt when default/empty) |
| `Manga to Real People V1 (CivitAI)` | [CivitAI #2984825](https://civitai.com/models/2984825/qwen-image-21-manga-to-real-people-v1) (`~159 MB`) | `1.0` (`0.7–0.9` softer); creator baseline `25` steps, `CFG=1.0`, `euler`/`simple` (auto-fills starter prompt when empty) |
| `MoreReal (CivitAI · NO8D)` | [CivitAI #2904424 v3374264](https://civitai.com/models/2904424/morereal?modelVersionId=3374264) | `0.8` (`0.5–0.6` stricter anime geometry); trigger `photorealistic` (auto-fills starter prompt when empty) |
| `Realism Transform [NSFW]` | [Google Drive](https://drive.google.com/file/d/1xqZIGblPDDWsYOAa6Onw6JxwWHRqk6kY/view?usp=sharing) ([CivitAI #2985682 v3384983](https://civitai.red/models/2985682/realism-transform?modelVersionId=3384983), opt-in) | `1.0`; trigger `transform into realistic style.` (auto-fills starter prompt when default/empty) |
| `Anime2Real Sunburst v2.5 [NSFW]` | [Google Drive](https://drive.google.com/file/d/1-mFtsAM6b8yd97XsN4-MrpbkhG_izHgc/view?usp=sharing) ([CivitAI #2959676 v3457198](https://civitai.red/models/2959676/anime2real-gpt-image-25-sunburst-edition?modelVersionId=3457198), opt-in) | `1.0`; auto-applies candid smartphone photorealism trigger prompt |
| `Detail Enhancer V1 (Elusarca)` | [reverentelusarca/elusarcas-qwen-2.1-detail-enhancer-lora](https://huggingface.co/reverentelusarca/elusarcas-qwen-2.1-detail-enhancer-lora) | `1.0`; trigger `enhance this image` (auto-fills starter prompt when default/empty) |
| `Restore (Skin / Photo)` | [ausboss/Qwen-Image-2.1-Restore-LoRA](https://huggingface.co/ausboss/Qwen-Image-2.1-Restore-LoRA) | `0.7` (author: `1.0` sharp, `0.5` blurry; warns if stacked with Consistency) |
| `Natural Exposure` | [prithivMLmods/Qwen-Image-2.1-Natural-Exposure-LoRA](https://huggingface.co/prithivMLmods/Qwen-Image-2.1-Natural-Exposure-LoRA) | `0.8`; trigger `Transform the image with balanced neutral exposure` |
| `Consistency` | [ausboss/Qwen-Image-2.1-Consistency-LoRA](https://huggingface.co/ausboss/Qwen-Image-2.1-Consistency-LoRA) | `0.8` |
| `BFS Head Swap V1.1` | [Alissonerdx/BFS-Best-Face-Swap](https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap/blob/main/docs/qwen-image-2.1.md) | `1.0`; trigger `head_swap:` |
| `Omni v0.2 (Uncensored) [NSFW]` | [chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1) (`640 MB`, opt-in) | `1.0`; auto-converts Kohya `lora_unet_*` keys to ComfyUI Qwen-Image-2.1 format so MLP layers load |
| `Turbo: DMD2 V1.5 (2-Step)` | [linoyts/Qwen-Image-2.1-DMD2-2steps](https://huggingface.co/linoyts/Qwen-Image-2.1-DMD2-2steps) (`64 MB`) | `1.0`, `2` steps, fixed `[1.0, 0.5]`, `CFG=1.0`, `euler`, KV cache off |
| `Turbo: Sarvam-Tez v1.1 (2-Step · T2I)` | [sarvamaigc/Qwen-Image-2.1-Sarvam-Tez](https://huggingface.co/sarvamaigc/Qwen-Image-2.1-Sarvam-Tez) (`1.25 GiB`, opt-in) | `1.0`, `2` steps, `{1, s_20, 0}` with `shift_terminal=0.02`, `CFG=1.0`, `euler`, KV cache off (note: trained for T2I only) |
| `Turbo: PrunaAI v0.2 (6-Step)` | [Comfy-Org / PrunaAI P-Q-Image-2.1 v0.2](https://huggingface.co/PrunaAI/P-Q-Image-2.1-Comfy) (`328 MB`) | `1.0`, `6` steps, dynamic-shifted `[1.0, 0.925, 0.85, 0.625, 0.375, 0.125]`, `CFG=1.0`, `euler`, KV cache on |

`auto_add_lora_triggers` is enabled by default and appends only missing documented triggers for active presets. Cell 2's checkboxes are optional — missing selected presets download automatically when needed. For CivitAI downloads that require login, paste your API key into `civitai_token` in Cell 2 (reused in-session by Cells 5, 6, and 6B) or add Colab Secret `CIVITAI_TOKEN`.

### Google Drive and space requirements (v2)

In Cell 1, enable `mount_google_drive` to read images from `/content/drive/MyDrive/...`. Enable `use_drive_for_models` to store/load weights from `MyDrive/Collab_Qwen_Studio/models/`, and `save_outputs_to_drive` to write results/ZIPs to `MyDrive/Collab_Qwen_Studio/output/`. Both storage flags mount Drive automatically. Change `drive_studio_folder` to another folder **relative to MyDrive** if desired.

- Base weights total about **13.6 GB** with default W4A8 text encoder + Texture-Fix VAE (`6.92 GB` diffusion model, `6.02 GB` W4A8 text encoder, `0.64 GB` VAE), or about **16.5 GB** if `use_w4a8_text_encoder = False` (INT8 text encoder). Allow **~16–20 GB free** with recommended LoRAs (~2.7–3.4 GB), plus space for outputs. A standard 15 GB Drive quota is not enough for all weights.
- Downloads to Drive use atomic sequential `.part` streaming to avoid corrupt half-written files on Drive FUSE. Existing runtime folders with files are never overwritten or deleted; start a fresh runtime to switch storage modes.

For local, GPU-free checks, install Pillow, requests, and websocket-client, then run `python -m unittest discover -s tests -v`. These mock downloads and inference and do not replace a live Colab GPU run.

---

## 🔍 AI Image Upscaler Studio (Kandinsky ImageSR 2.0)

[![Open Upscaler in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AadishY/Collab/blob/main/AI_Image_Upscaler_Studio.ipynb)

**`AI_Image_Upscaler_Studio.ipynb`** is a standalone 2-cell Gradio 5/6 studio for **promptless ×1 / ×2 / ×4 super-resolution** using **Kandinsky ImageSR 2.0 GGUF** on **Google Colab (1× T4)** and **Kaggle (2× T4 parallel or P100)**.

1. **Cell 1 (`Box 1`)** detects hardware/storage (stores weights in `/tmp` on Kaggle to stay under the 20 GB `/kaggle/working` quota), checks dependency minimums for `kandinsky-image-sr>=1.1.3` (`diffusers>=0.41`, `transformers>=5.20`, `huggingface-hub>=1.32`, `safetensors>=0.8`, `gguf>=0.19`), gates `HF_HUB_ENABLE_HF_TRANSFER` on installed `hf_transfer`, and installs pinned prebuilt **NATTEN** wheels from `https://natten.org/install/` + `https://whl.natten.org` **only on native BF16 GPUs** (skips automatically on T4/P100 FP16, where Flash 2B uses PyTorch neighborhood SDPA).
   - Default Slot 1: `kandinskylab/Kandinsky-ImageSR-2.0-GGUF` (`Q8_0`, 4.24 GB), or toggle `USE_KANDINSKY_4B_Q6_K = True` for `Xylolabs/Kandinsky-ImageSR-2.0-GGUF` (`Q6_K`, 3.30 GB).
   - Slot 2: `kandinskylab/Kandinsky-ImageSR-2.0-Flash-GGUF` (`Flash 2B Q8_0`, 2.20 GB).
2. **Cell 2 (`Box 2`)** launches the Gradio studio (`kandinsky_worker.py` + `studio_app.py`) with:
   - Single-GPU in-process mode (low RAM on Colab) and isolated dual-GPU work-stealing worker pool on Kaggle 2× T4 (with race-free requeue if a worker dies mid-batch).
   - Exact baked-timestep snapping (`BAKED_TIMESTEPS`, 26 values) so `one_step_t` overrides never crash the pipeline.
   - EXIF orientation transpose + ICC color profile preservation, meaningful-alpha preservation, optional LAB Color Lock & unsharp mask, graceful TAEF1 fallback, and instant zero-GPU PNG/JPG/WebP re-encoding (hardlinked PNG export to avoid doubling 4K disk usage).
   - Bulk/batch mode accepting PNG/JPG/WebP/BMP/TIFF or `.zip` archives (`is_relative_to()` path guard), capping gallery previews at 100 thumbnails (old run folders pruned automatically), skipping empty ZIPs when all fail, and returning all succeeded outputs inside the `.zip`.

---

## ✨ Studio Capabilities

| Studio Cell | Task | Primary Model / LoRA | Description |
| :--- | :--- | :--- | :--- |
| **Cell 4** | **Text-to-Image** | Qwen-Image-2.1 Base (INT8) | Text prompt generation up to 2K (2048×2048) with aspect-ratio presets. |
| **Cell 5** | **Single-Image Edit** | `Qwen2.1_Anything2RealCharacters` | Transform drawings, anime, or 3D art into photorealistic humans, or execute instruction edits. |
| **Cell 6** | **Dedicated Head Swap** | `bfs_head_v1.1_qwen_2.1` | Replace head and facial identity while strictly preserving target scene lighting, pose, and background. |
| **Cell 7** | **Dedicated Body Swap** | `bfs_body_swap_v1.0_qwen_2.1` | Transfer full body, outfit, and proportions from a reference person while preserving the target scene background. |

---

## 🌟 Key Features

### 1. 🎛️ Interactive LoRA Dropdown Selectors
No need to manually type model paths. Every studio cell includes interactive form dropdowns for both **Primary** and **Secondary** LoRAs:
- `None`
- `bfs_head_v1.1_qwen_2.1.safetensors` *(Face & Head Swap)*
- `bfs_body_swap_v1.0_qwen_2.1.safetensors` *(Full Body & Clothing Transfer)*
- `Qwen2.1_Anything2RealCharacters.safetensors` *(Style to Photorealism)*
- `p_qwen_image_2.1_8step_v0.1.safetensors` *(8-Step Turbo Acceleration)*
- `Custom (Enter filename below)` *(For user-downloaded models from Civitai/HuggingFace/Drive)*

### 2. ⚡ Speed & VRAM Saver (Aspect-Preserving Fast Mode)
A single toggle that cuts rendering time by **2.5× to 3×** while strictly preserving the target image's exact aspect ratio:
- `lower_dimensions_for_speed = True`
- `speed_target_resolution = "0.6 Megapixels (Fastest / Low VRAM)"`
- Automatically calculates 32-pixel DiT aligned dimensions matching the native aspect ratio of your target scene.

### 3. 🔗 Multi-LoRA Chaining & Turbo Auto-Optimizer
- Run identity or style LoRAs simultaneously with the **8-step Turbo LoRA** (`p_qwen_image_2.1_8step_v0.1.safetensors`).
- **Auto-Optimize Turbo Steps:** Automatically sets sampling steps to `8` when the turbo LoRA is active, reducing render times from ~45s to **~8-12 seconds** on Colab T4.

### 4. 🛡️ Self-Healing Engine & Out-of-Order Execution
- Engine utilities are shared across cells via `qwen_studio_utils.py`.
- **Run in any order:** Run **Cell 1** once, and you can jump straight to **Cell 5 (Edit)**, **Cell 6 (Head Swap)**, or **Cell 7 (Body Swap)** without having to run previous cells.
- The engine automatically verifies and launches the backend server in the background if it is offline.
- Automatic VRAM cache purging (`purge_backend_memory()`) prevents CUDA Out-Of-Memory errors.

### 5. 🎚️ Sampler & Scheduler Dropdown Controls
Every generation cell now includes interactive dropdowns for sampling algorithms and noise schedules:
- **Default Sampler:** `euler` (standard, high stability)
- **Advanced Sampler:** `er_sde` (extended stochastic SDE solver for enhanced textural micro-detail), along with `euler_ancestral`, `dpmpp_2m`, `dpmpp_sde`, `dpmpp_2m_sde`, `heun`, `ddim`, `uni_pc`.
- **Default Scheduler:** `simple` (standard, stable)
- **Alternative Schedulers:** `beta` (smooth noise schedule recommended for modern diffusion models), `normal`, `karras`, `exponential`, `sgm_uniform`, `ddim_uniform`.

### 6. 📸 Live Visual Image Previews
- Before generation begins, input images are displayed in clean side-by-side comparison cards with source dimensions and aspect ratio tags.
- Output images are rendered at full resolution and saved locally to `/content/output/`.

---

## 📖 Step-by-Step Usage Guide

### Step 1: Environment Setup & Model Sync
Run **Cell 1 (`1. Environment Setup & Model Synchronization`)**:
- Installs `uv`, `aria2`, PyTorch with CUDA 12.4, and ComfyUI.
- Downloads official INT8 weights (`qwen_image_2.1_int8_convrot.safetensors`, `qwen3vl_8b_int8_convrot.safetensors`, and BF16 VAE).
- Initializes `/content/output/` and shared engine utilities.

### Step 2: (Optional) LoRA Pre-Downloader
Run **Cell 2 (`2. Preset LoRAs & Custom LoRA Downloader`)**:
- Toggle checkboxes to download preset LoRAs or enter custom Civitai / Hugging Face links.
- *Note:* If you skip this cell, the generation cells will automatically download missing preset LoRAs on the fly when selected!

### Step 3: Choose Your Studio & Generate!

#### 🎨 Text-to-Image Generation (Cell 4)
- Enter your prompt and optional negative prompt.
- Select aspect ratio (`5:4`, `16:9`, `9:16`, `1:1`, `21:9`, etc.) or choose `2K High-Res (2048x2048)`.
- Enable LoRAs from the dropdown and click Run!

#### 🖼️ Single-Image Editing & Style-to-Real (Cell 5)
- Choose `upload` (prompts file picker) or `path_or_url`.
- Use the default `Anything2RealCharacters` LoRA to turn anime, 3D avatars, or sketches into photorealistic humans.
- Reference `<image1>` directly in your prompt (e.g. `transform <image1> into a real human, 8k uhd`).

#### 👤 Dedicated Head Swap (Cell 6)
- **Picture 1 (`<image1>`) [TARGET BASE SCENE]:** The person whose body, pose, clothing, lighting, camera angle, and background are strictly kept.
- **Picture 2 (`<image2>`) [REFERENCE HEAD]:** The reference face whose identity and hair are transferred into Picture 1.
- Output strictly inherits Picture 1's aspect ratio.

#### 🧍 Dedicated Body Swap (Cell 7)
- **Image 1 (`<image1>`) [TARGET SCENE]:** The scene whose pose, framing, lighting, and background are kept.
- **Image 2 (`<image2>`) [REFERENCE PERSON]:** The reference person whose clothing, body shape, and proportions are transferred.
- Includes automatic 0.59 MP token-bleed protection to guarantee the target scene's background is preserved.

---

## 📦 Preset LoRA Registry

| LoRA Filename | Hugging Face Source | Recommended Use |
| :--- | :--- | :--- |
| `bfs_head_v1.1_qwen_2.1.safetensors` | [Alissonerdx/BFS-Best-Face-Swap](https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap) | Dedicated Head & Face Swap (Cell 6) |
| `bfs_body_swap_v1.0_qwen_2.1.safetensors` | [Alissonerdx/BFS-Best-Face-Swap](https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap) | Dedicated Body & Clothing Swap (Cell 7) |
| `Qwen2.1_Anything2RealCharacters.safetensors` | [WarmBloodAban/Qwen-Image-2.1-LoRAs](https://huggingface.co/WarmBloodAban/Qwen-Image-2.1-LoRAs) | Style-to-Real Characters & Image Edit (Cell 5) |
| `p_qwen_image_2.1_8step_v0.1.safetensors` | [PrunaAI/Pruna-Qwen-Image-2.1](https://huggingface.co/PrunaAI/Pruna-Qwen-Image-2.1) | 8-Step Turbo Acceleration across all cells |

---

## 🛠️ Hardware Requirements

- **GPU:** Minimum 12 GB VRAM (Google Colab free **T4 GPU with 15 GB VRAM** is supported).
- **RAM:** Standard 12.7 GB system RAM.
- **Disk:** ~25 GB free disk space in Colab environment.

---

## 📄 License & Credits

- Based on the [Qwen-Image-2.1](https://github.com/QwenLM) architecture by the Qwen Team / Alibaba Cloud.
- Built on [ComfyUI](https://github.com/comfyanonymous/ComfyUI) by comfyanonymous.
- Special thanks to [Alissonerdx](https://huggingface.co/Alissonerdx) for the BFS models and [AI With Chucky](https://youtube.com/@AIWithChucky).
