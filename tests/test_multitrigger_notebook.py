"""Offline checks for Qwen_Image_2_1_MultiTrigger_LoRA_Trainer.ipynb (Colab T4, Kaggle 2xT4, HF Buckets)."""

import ast
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock
import zipfile

from PIL import Image

NOTEBOOK = Path(__file__).resolve().parents[1] / "Qwen_Image_2_1_MultiTrigger_LoRA_Trainer.ipynb"


def load_notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def cell_src(cell):
    return "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]


def load_cell_funcs(cell, wanted_names, extra_ns=None):
    tree = ast.parse(cell_src(cell))
    ns = dict(extra_ns or {})
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted_names:
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, f"{node.name}.py", "exec"), ns)
    return ns


def extract_cell_string_assign(cell, var_name):
    tree = ast.parse(cell_src(cell))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == var_name and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    return node.value.value
    raise AssertionError(f"{var_name} string constant not found")


class MultiTriggerTrainerTests(unittest.TestCase):
    def setUp(self):
        self.nb = load_notebook()
        self.code_cells = [c for c in self.nb["cells"] if c["cell_type"] == "code"]

    def test_valid_nbformat4_t4_metadata_and_zero_drive_mount(self):
        self.assertEqual(self.nb["nbformat"], 4)
        self.assertEqual(self.nb["metadata"]["colab"]["gpuType"], "T4")
        self.assertNotIn("machine_shape", self.nb["metadata"]["colab"])
        cells = self.nb["cells"]
        self.assertEqual(len(self.code_cells), 7)
        self.assertEqual(cells[0]["cell_type"], "markdown")

        all_code = "\n".join(cell_src(c) for c in self.code_cells)
        all_text = "\n".join(cell_src(c) for c in cells)
        for banned in (
            "drive.mount",
            "/content/drive",
            "google.colab.drive",
            "from google.colab import drive",
            "DRIVE_PROJECT_DIR",
            "MOUNT_GOOGLE_DRIVE",
            "BACKUP_CAPTIONS_TO_DRIVE",
            "SYNC_EDITS_TO_DRIVE_BACKUP",
            "SET_A_DRIVE_PATH",
            "SET_B_DRIVE_PATH",
            "ENABLE_A100_SAMPLING",
            "A100_80GB",
            "A100_40GB",
            "L4_24GB",
        ):
            self.assertNotIn(banned, all_code, f"Found banned reference in code: {banned}")
        self.assertNotIn("/content/drive", all_text)
        self.assertNotIn("drive.mount", all_text)

        for i, c in enumerate(cells):
            if c["cell_type"] == "code":
                self.assertGreater(i, 0)
                self.assertEqual(cells[i - 1]["cell_type"], "markdown", f"Code cell {i} lacks preceding markdown cell")
                self.assertEqual(c["outputs"], [])
                self.assertIsNone(c["execution_count"])
                src = cell_src(c)
                compile(src, f"cell_{i}.py", "exec")
                self.assertNotIn("# TODO", src)
                self.assertNotIn("FIXME", src)

        overview = cell_src(cells[0])
        for tok in ("sb_face", "sb_body", "sb_n", "huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated", "HF_BUCKET_ID", "Kaggle", "Dual T4"):
            self.assertIn(tok, overview)

    def test_cell2_platform_bucket_id_helper_code_and_reqs_expansion(self):
        cell2 = self.code_cells[0]
        src2 = cell_src(cell2)
        for req in ("HF_BUCKET_ID", "HF_BUCKET_PREFIX", "HF_BUCKET_PRIVATE", "HF_BUCKET_REGION", "AUTO_CREATE_BUCKET", "kaggle_secrets", "UserSecretsClient", "google.colab import userdata"):
            self.assertIn(req, src2)

        ns2 = load_cell_funcs(
            cell2,
            {"detect_platform", "resolve_bucket_id", "_expand_requirements_file", "_coerce_secret_str", "_load_hf_token"},
            {"os": os, "sys": sys, "Path": Path, "Optional": __import__("typing").Optional, "List": list, "Any": object, "getpass": mock.Mock()},
        )
        # Ensure getpass returning a dict (Colab frontend quirk) never crashes with AttributeError
        self.assertEqual(ns2["_coerce_secret_str"]("  hf_abc  "), "hf_abc")
        self.assertEqual(ns2["_coerce_secret_str"](b"hf_bytes\n"), "hf_bytes")
        self.assertEqual(ns2["_coerce_secret_str"]({"value": " hf_wrapped "}), "hf_wrapped")
        self.assertEqual(ns2["_coerce_secret_str"]({"error": "cancelled"}), "")
        self.assertEqual(ns2["_coerce_secret_str"](None), "")
        ns2["getpass"].getpass.return_value = {}
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ns2["_load_hf_token"]("local"), "")
            self.assertEqual(ns2["_load_hf_token"]("local", " hf_manual_123 "), "hf_manual_123")
        ns2["getpass"].getpass.return_value = {"value": "hf_dict_tok"}
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ns2["_load_hf_token"]("local"), "hf_dict_tok")
        self.assertEqual(ns2["resolve_bucket_id"]("my-bucket", "alice"), "alice/my-bucket")
        self.assertEqual(ns2["resolve_bucket_id"]("org/shared-bucket", "alice"), "org/shared-bucket")
        self.assertEqual(ns2["resolve_bucket_id"]("hf://buckets/org/shared-bucket/sub/dir/", "alice"), "org/shared-bucket")
        with self.assertRaises(ValueError):
            ns2["resolve_bucket_id"]("", "alice")
        with self.assertRaises(ValueError):
            ns2["resolve_bucket_id"]("bad bucket name", "alice")

        with mock.patch.dict(os.environ, {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}):
            self.assertEqual(ns2["detect_platform"](), "kaggle")

        # Validate generated hf_bucket_utils.py compiles, uses dest= (NOT destination=), and guards prefix with trailing /
        helper_src = extract_cell_string_assign(cell2, "HELPER_CODE")
        compile(helper_src, "hf_bucket_utils.py", "exec")
        self.assertIn("api.sync_bucket(source=", helper_src)
        self.assertIn("dest=", helper_src)
        self.assertNotIn("destination=", helper_src)
        self.assertIn('query_prefix = f"{rp}/" if rp else None', helper_src)
        self.assertNotIn("description=", src2)
        self.assertIn("importlib.reload(hfb)", src2)
        self.assertIn("WRITE + READ round-trip", src2)

        # Verify hf_bucket_utils.py end-to-end against a mocked HfApi matching v1.23.0 signatures
        fake_api = mock.Mock()
        fake_api.list_bucket_tree.return_value = [
            types.SimpleNamespace(path="run1/outputs/ck.safetensors", size=123),
        ]
        fake_hf = types.ModuleType("huggingface_hub")
        fake_hf.HfApi = mock.Mock(return_value=fake_api)
        hfb_ns = {}
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}), mock.patch.dict(os.environ, {"HF_TOKEN": "hf_test_token"}):
            exec(compile(helper_src, "hf_bucket_utils.py", "exec"), hfb_ns)
            listed = hfb_ns["list_remote_files"]("alice/my-bucket", "run1", "outputs")
            self.assertEqual(listed, [{"path": "run1/outputs/ck.safetensors", "size": 123}])
            fake_api.list_bucket_tree.assert_called_with("alice/my-bucket", prefix="run1/outputs/", recursive=True, token="hf_test_token")
            with tempfile.TemporaryDirectory() as tmp:
                local_d = Path(tmp)
                (local_d / "a.txt").write_text("ok", encoding="utf-8")
                hfb_ns["sync_local_to_bucket"](local_d, "alice/my-bucket", "run1", "dataset_final")
                fake_api.sync_bucket.assert_called_once()
                _, kw = fake_api.sync_bucket.call_args
                self.assertEqual(kw["source"], str(local_d))
                self.assertEqual(kw["dest"], "hf://buckets/alice/my-bucket/run1/dataset_final")
                self.assertFalse(kw["delete"])
                hfb_ns["upload_single_file"](local_d / "a.txt", "alice/my-bucket", "run1", "dataset_final/a.txt")
                fake_api.batch_bucket_files.assert_called_once_with("alice/my-bucket", add=[(str(local_d / "a.txt"), "run1/dataset_final/a.txt")], token="hf_test_token")
                pulled = hfb_ns["sync_bucket_to_local"]("alice/my-bucket", "run1", "outputs", local_d)
                self.assertEqual(pulled, 1)

        # Ensure HF_TOKEN is not written into project_state.json
        state_idx = src2.index("state_data = {")
        state_block = src2[state_idx:src2.index("STATE_FILE.write_text")]
        self.assertNotIn("HF_TOKEN", state_block)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "requirements_base.txt").write_text(
                "torch>=2.6\ntorchvision\ntransformers==5.5.3\nopencv-python\ntorchcodec==0.15.0\nmatplotlib==3.10.1\nsafetensors\n", encoding="utf-8"
            )
            (root / "requirements.txt").write_text(
                "-r requirements_base.txt\nscipy==1.12.0\n", encoding="utf-8"
            )
            reqs = ns2["_expand_requirements_file"](root / "requirements.txt")
        self.assertEqual(reqs, ["transformers==5.5.3", "matplotlib", "safetensors"])

    def test_upload_manager_hf_bucket_kaggle_and_zip_safety(self):
        cell3 = self.code_cells[1]
        src3 = cell_src(cell3)
        for req in ("Pull existing from HF Storage Bucket", "Kaggle Input / Local Folder / ZIP Path", "SYNC_UPLOADS_TO_HF_BUCKET", "raw_uploads/set_A_main", "raw_uploads/set_B_n"):
            self.assertIn(req, src3)

        ns = load_cell_funcs(
            cell3,
            {"_safe_stem", "_file_sha1_short", "normalize_and_save_image", "extract_zip_safely", "import_source_into_set"},
            {
                "Path": Path, "re": re, "hashlib": hashlib, "os": os, "shutil": shutil,
                "zipfile": zipfile, "Image": Image, "ImageOps": __import__("PIL.ImageOps", fromlist=["ImageOps"]),
                "ALLOWED_EXTS": {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"},
                "JPEG_SAVE_QUALITY": 95, "MAX_IMAGE_LONG_EDGE": 2048,
                "List": list, "Dict": dict, "Tuple": tuple, "Any": object,
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            dest_a = t / "set A with spaces"
            dest_a.mkdir()
            src_zip = t / "uploads.zip"
            sibling = t / "extract_2"
            sibling.mkdir()
            with zipfile.ZipFile(src_zip, "w") as zf:
                b1 = io.BytesIO()
                Image.new("RGBA", (128, 128), (10, 200, 30, 128)).save(b1, format="PNG")
                zf.writestr("portrait.png", b1.getvalue())
                zf.writestr("duplicate_copy.png", b1.getvalue())
                zf.writestr("corrupt.jpg", b"not an image")
                zf.writestr("../extract_2/evil.png", b1.getvalue())
                zf.writestr("__MACOSX/._portrait.png", b1.getvalue())

            res = ns["import_source_into_set"]([src_zip], dest_a, "setA", False)
            self.assertEqual(res["added"], 1)
            self.assertGreaterEqual(res["duplicates"], 1)
            self.assertEqual(len(res["failed"]), 1)
            self.assertFalse(list(sibling.iterdir()))
            saved = list(dest_a.glob("*.jpg"))
            self.assertEqual(len(saved), 1)
            with Image.open(saved[0]) as im:
                self.assertEqual(im.mode, "RGB")

    def test_splitter_crop_math_and_balance_guards(self):
        cell4 = self.code_cells[2]
        src4 = cell_src(cell4)
        self.assertIn("INCLUDE_UNDETECTED_FACES_IN_BODY = False", src4)
        self.assertIn("NCAT_BALANCE_REPEATS", src4)
        self.assertIn("SYNC_SPLIT_DATASET_TO_HF_BUCKET", src4)

        ns = load_cell_funcs(
            cell4,
            {"build_face_crop_box", "build_body_isolate_image", "_sample_subset"},
            {"Image": Image, "Tuple": tuple, "Optional": __import__("typing").Optional, "random": __import__("random")},
        )
        # Ensure _sample_subset sorts dict items by 'path' without TypeError
        dict_items = [{"path": Path(f"setA_{i:03d}.jpg"), "idx": i} for i in range(10)]
        sampled = ns["_sample_subset"](dict_items, 0.5, seed=101)
        self.assertEqual(len(sampled), 5)
        self.assertEqual([str(x["path"]) for x in sampled], sorted(str(x["path"]) for x in sampled))
        box = ns["build_face_crop_box"]((400, 100, 200, 200), 1000, 1500)
        self.assertGreaterEqual(box[0], 0)
        self.assertGreaterEqual(box[1], 0)
        self.assertLessEqual(box[2], 1000)
        self.assertLessEqual(box[3], 1500)

        full_im = Image.new("RGB", (800, 1600), (100, 120, 140))
        body_cropped = ns["build_body_isolate_image"](full_im, (300, 120, 200, 200), auto_crop_below_chin=True)
        self.assertIsNotNone(body_cropped)
        self.assertLess(body_cropped.height, full_im.height)
        self.assertEqual(ns["build_body_isolate_image"](full_im, (300, 120, 200, 200), auto_crop_below_chin=False).size, full_im.size)
        self.assertIsNone(ns["build_body_isolate_image"](Image.new("RGB", (512, 512), (10, 10, 10)), (100, 50, 300, 320), auto_crop_below_chin=True))

    def test_captioner_dual_t4_sharding_worker_compile_and_scrubber(self):
        cell5 = self.code_cells[3]
        src5 = cell_src(cell5)
        for req in (
            "USE_DUAL_T4_PARALLEL_CAPTIONING",
            "CUDA_VISIBLE_DEVICES",
            "SYNC_CAPTIONS_TO_HF_BUCKET",
            "huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated",
            "prithivMLmods/Qwen3-VL-8B-Instruct-abliterated-v2",
            "huihui-ai/Huihui-Qwen3-VL-4B-Instruct-abliterated",
            "CUSTOM_N_OMIT_RULES",
            "CUSTOM_N_CAPTION_INSTRUCTION",
            "PAIR_N_WITH_FACE_BODY",
            "OVERWRITE_CAPTIONS",
            "del vlm_model",
            "del vlm_processor",
            "torch.cuda.empty_cache()",
        ):
            self.assertIn(req, src5)

        # Ensure embedded dual-T4 worker script compiles cleanly
        worker_match = re.search(r'worker_script\.write_text\(r"""(.*?)"""', src5, re.S)
        self.assertIsNotNone(worker_match, "Dual-T4 worker script block missing")
        compile(worker_match.group(1), "_vlm_caption_worker.py", "exec")

        ns = load_cell_funcs(
            cell5,
            {"parse_forbidden_terms", "scrub_forbidden_words", "is_refusal_or_empty", "compose_final_caption", "detect_bucket", "is_valid_existing_caption", "split_jobs_into_shards"},
            {"re": re, "Path": Path, "List": list, "Dict": dict, "Tuple": tuple},
        )
        # Sharding keeps repeat copies from the same source on the SAME shard
        jobs = [("ncat_0001.jpg", "ncat"), ("ncat_0002_rep2.jpg", "ncat"), ("face_0001.jpg", "face"), ("body_0001.jpg", "body")]
        src_map = {"ncat_0001.jpg": "b1.jpg", "ncat_0002_rep2.jpg": "b1.jpg", "face_0001.jpg": "a1.jpg", "body_0001.jpg": "a1.jpg"}
        shards = ns["split_jobs_into_shards"](jobs, 2, src_map)
        self.assertEqual(len(shards), 2)
        flat = [item for s in shards for item in s]
        self.assertEqual(len(flat), 4)
        for s in shards:
            names = {x[0] for x in s}
            if "ncat_0001.jpg" in names:
                self.assertIn("ncat_0002_rep2.jpg", names)

        # Verify sample-tailored face/body/bindi omission + custom_n defaults to body shape ONLY (no socks)
        for req_tok in ("bindi", "face-framing tendrils", "gigantic thighs", "huge hips", "thigh-high socks", "ribbed knit socks", "varsity stripes", "stretch marks"):
            self.assertIn(req_tok, src5.lower())
        fn_words = extract_cell_string_assign(cell5, "FORBIDDEN_N_WORDS")
        fb_words = extract_cell_string_assign(cell5, "FORBIDDEN_BODY_WORDS")
        self.assertNotIn("sock", fn_words.lower())
        self.assertNotIn("sock", extract_cell_string_assign(cell5, "CUSTOM_N_OMIT_RULES").lower())
        self.assertIn("gigantic thighs", fn_words.lower())
        self.assertIn("thigh-high socks", fb_words.lower())
        self.assertNotIn("replace this text", extract_cell_string_assign(cell5, "CUSTOM_N_OMIT_RULES").lower())
        body_terms = ns["parse_forbidden_terms"](fb_words)
        scrubbed_body = ns["scrub_forbidden_words"](
            "a thick bbw woman with huge hips and gigantic thighs wearing white ribbed knit thigh-high socks with red and blue stripes, a purple bikini in a garden",
            body_terms,
        )
        for leaked in ("bbw", "huge hips", "gigantic thighs", "thigh-high socks", "ribbed knit", "red and blue stripes"):
            self.assertNotIn(leaked, scrubbed_body.lower())
        self.assertIn("purple bikini", scrubbed_body.lower())
        self.assertIn("garden", scrubbed_body.lower())
        face_terms = ns["parse_forbidden_terms"](extract_cell_string_assign(cell5, "FORBIDDEN_FACE_WORDS"))
        scrubbed_face = ns["scrub_forbidden_words"]("smiling with a black bindi and dark brown eyes, wearing gold jhumka earrings", face_terms)
        self.assertNotIn("bindi", scrubbed_face.lower())
        self.assertNotIn("dark brown eyes", scrubbed_face.lower())
        self.assertIn("smiling", scrubbed_face.lower())
        self.assertIn("jhumka", scrubbed_face.lower())

        terms = ns["parse_forbidden_terms"]("blue eyes, slim waist, sb_body")
        self.assertEqual(ns["scrub_forbidden_words"]("with blue eyes and smiling in a studio", terms), "smiling in a studio.")
        self.assertTrue(ns["is_refusal_or_empty"]("I cannot describe this image."))
        self.assertEqual(ns["compose_final_caption"]("sb_body", "wearing a coat."), "sb_body, wearing a coat.")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "face_0001.txt"
            self.assertFalse(ns["is_valid_existing_caption"](p, "sb_face"))
            p.write_text("sb_face, smiling, studio light", encoding="utf-8")
            self.assertTrue(ns["is_valid_existing_caption"](p, "sb_face"))

    def test_cell6_hf_sync_and_cell7_t4_only_config(self):
        src6 = cell_src(self.code_cells[4])
        self.assertIn("SYNC_EDITS_TO_HF_BUCKET", src6)
        self.assertIn("missing expected trigger", src6)
        self.assertIn("allowed_paths=[str(FINAL_DIR), str(WORK_ROOT)]", src6)

        cell7 = self.code_cells[5]
        src7 = cell_src(cell7)
        for req in ("SWAP_UNCENSORED_QWEN3VL_TE", "TRAIN_GPU_INDEX", "TRAIN_DTYPE", "HF_BUCKET_SYNC_INTERVAL_SEC", "delete=False", "MAX_SAVES_TO_KEEP = 3"):
            self.assertIn(req, src7)

        ns7 = load_cell_funcs(
            cell7,
            {"build_aitoolkit_config", "prepare_uncensored_extras_bundle"},
            {"Dict": dict, "List": list, "Any": object, "Path": Path, "os": os, "shutil": shutil},
        )
        fake_hf = types.ModuleType("huggingface_hub")
        fake_hf.snapshot_download = mock.Mock()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
            with self.assertRaisesRegex(ValueError, "8B Qwen3-VL"):
                ns7["prepare_uncensored_extras_bundle"]("huihui-ai/Huihui-Qwen3-VL-4B-Instruct-abliterated", Path(tmp))

        cfg = ns7["build_aitoolkit_config"](
            {"tier": "DUAL_T4_16GB", "offload_tr_pct": 1.0, "offload_te_pct": 1.0},
            "/tmp/dataset_final", "/kaggle/working/out", "run1",
            "Comfy-Org/Qwen-Image-2.1", "Qwen/Qwen-Image-2.1",
            32, 1800, 250, 3, 1e-4, 0.05, [512, 768, 1024], "cosine", 2, 1.0, "fp16",
        )
        p = cfg["config"]["process"][0]
        self.assertEqual(p["model"]["arch"], "qwen_image_2")
        self.assertTrue(p["model"]["quantize"])
        self.assertEqual(p["model"]["qtype"], "convrot8")
        self.assertTrue(p["model"]["quantize_te"])
        self.assertEqual(p["model"]["qtype_te"], "convrot8")
        self.assertTrue(p["model"]["low_vram"])
        self.assertTrue(p["model"]["layer_offloading"])
        self.assertEqual(p["train"]["batch_size"], 1)
        self.assertEqual(p["train"]["dtype"], "fp16")
        self.assertEqual(p["train"]["lr_scheduler"], "cosine")
        self.assertEqual(p["train"]["gradient_accumulation_steps"], 2)
        self.assertTrue(p["train"]["disable_sampling"])
        self.assertTrue(p["train"]["skip_first_sample"])
        self.assertTrue(p["train"]["cache_text_embeddings"])
        self.assertTrue(p["datasets"][0]["cache_text_embeddings"])
        self.assertTrue(p["datasets"][0]["cache_latents_to_disk"])
        self.assertFalse(p["datasets"][0]["shuffle_tokens"])

        # Default bf16 fallback
        cfg_bf = ns7["build_aitoolkit_config"](
            {"tier": "T4_16GB"}, "/tmp/d", "/tmp/o", "r", "Comfy-Org/Qwen-Image-2.1", "Qwen/Qwen-Image-2.1",
            32, 1800, 250, 3, 1e-4, 0.05, [512, 768, 1024],
        )
        self.assertEqual(cfg_bf["config"]["process"][0]["train"]["dtype"], "bf16")

    def test_cell8_gguf_pruna_workflow_and_custom_node(self):
        import math
        cell8 = self.code_cells[6]
        src8 = cell_src(cell8)
        for req in (
            "unsloth/Qwen-Image-2.1-GGUF",
            "qwen-image-2.1-Q4_K_M.gguf",
            "leejet/ComfyUI-GGUF",
            "qwen3vl_8b_w4a8.safetensors",
            "qwen_image_2.1_vae_bf16.safetensors",
            "p_q_image_2.1_6_steps_v0.2_comfyui_bf16.safetensors",
            "EmptyQwenImage21Latent",
            "allowed_paths=[str(OUTPUT_DIR), str(MODELS_DIR), str(CACHE_ROOT)]",
            "sb_face, sb_body",
        ):
            self.assertIn(req, src8)

        # Embedded custom node compiles cleanly
        node_match = re.search(r'CUSTOM_NODE_CODE = """(.*?)"""', src8, re.S)
        self.assertIsNotNone(node_match)
        compile(node_match.group(1), "qwen21_mt_nodes.py", "exec")

        ns8 = load_cell_funcs(
            cell8,
            {"compute_pruna_6step_sigmas", "build_gguf_comfy_workflow", "_prepend_trigger", "merge_checkpoint_choices"},
            {"Path": Path, "List": list, "Dict": dict, "Any": object, "math": math, "PRUNA_V02_6STEP_NODES": (1.0, 0.925, 0.85, 0.625, 0.375, 0.125)},
        )
        sig_str = ns8["compute_pruna_6step_sigmas"](832, 1152)
        sig_vals = [float(x.strip()) for x in sig_str.split(",")]
        self.assertEqual(len(sig_vals), 7)  # 6 steps + trailing 0.0
        self.assertEqual(sig_vals[0], 1.0)
        self.assertEqual(sig_vals[-1], 0.0)
        self.assertTrue(all(sig_vals[i] > sig_vals[i + 1] for i in range(6)))

        wf_p = ns8["build_gguf_comfy_workflow"](
            "sb_face, sb_body, wearing a dress", "blurry",
            "qwen-image-2.1-Q4_K_M.gguf", "qwen3vl_8b_w4a8.safetensors", "qwen_image_2.1_vae_bf16.safetensors",
            "mt_ckpt.safetensors", 0.9, True, "p_q_image_2.1_6_steps_v0.2_comfyui_bf16.safetensors", 1.0,
            832, 1152, 6, 1.0, 42,
        )
        self.assertEqual(wf_p["unet_loader"]["class_type"], "UnetLoaderGGUF")
        self.assertEqual(wf_p["lora_subject"]["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(wf_p["lora_pruna"]["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(wf_p["empty_latent"]["class_type"], "EmptyQwenImage21Latent")
        self.assertEqual(wf_p["sampler"]["class_type"], "SamplerCustomAdvanced")
        self.assertEqual(wf_p["text_encode"]["inputs"]["negative_prompt"], "")

        wf_std = ns8["build_gguf_comfy_workflow"](
            "sb_face, portrait", "blurry",
            "qwen-image-2.1-Q4_K_M.gguf", "qwen3vl_8b_w4a8.safetensors", "qwen_image_2.1_vae_bf16.safetensors",
            "mt_ckpt.safetensors", 1.0, False, "p_q_image_2.1_6_steps_v0.2_comfyui_bf16.safetensors", 1.0,
            832, 1152, 20, 3.5, 99,
        )
        self.assertEqual(wf_std["sampler"]["class_type"], "KSampler")
        self.assertEqual(wf_std["text_encode"]["inputs"]["negative_prompt"], "blurry")
        self.assertNotIn("lora_pruna", wf_std)

        self.assertEqual(ns8["_prepend_trigger"]("sb_body", "sb_face, standing in studio"), "sb_body, standing in studio")
        self.assertEqual(ns8["_prepend_trigger"]("sb_n", ""), "sb_n, ")

        merged = ns8["merge_checkpoint_choices"](
            ["/kaggle/working/out/run1/ckpt_000500.safetensors"],
            [
                {"path": "myrun/outputs/run1/ckpt_000500.safetensors", "size": 100},
                {"path": "myrun/outputs/run1/ckpt_000250.safetensors", "size": 100},
                {"path": "myrun/outputs/run1/state.json", "size": 10},
            ],
            "myrun",
        )
        self.assertEqual(merged, ["/kaggle/working/out/run1/ckpt_000500.safetensors", "hf://run1/ckpt_000250.safetensors"])


if __name__ == "__main__":
    unittest.main()
