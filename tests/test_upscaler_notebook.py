"""Offline checks for AI_Image_Upscaler_Studio.ipynb (no GPU or model downloads)."""

import ast
import importlib.util
import io
import json
import os
from pathlib import Path
import queue
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock
import zipfile

import numpy as np
from PIL import Image

NOTEBOOK = Path(__file__).resolve().parents[1] / "AI_Image_Upscaler_Studio.ipynb"


def load_notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def cell_source(cell):
    return "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]


def extract_embedded_sources(notebook):
    c1 = cell_source(notebook["cells"][1])
    tree = ast.parse(c1)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("KANDINSKY_WORKER_SOURCE", "STUDIO_APP_SOURCE"):
                out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def _make_fake_torch():
    t = types.ModuleType("torch")
    t.float16 = "float16"
    t.bfloat16 = "bfloat16"
    t.float32 = "float32"

    class _NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    t.inference_mode = lambda *a, **kw: _NoGrad()
    t.no_grad = lambda *a, **kw: _NoGrad()
    t.nn = types.SimpleNamespace(Parameter=type("Parameter", (), {}))
    t.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace(benchmark=False))
    t.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        device_count=lambda: 0,
        empty_cache=lambda: None,
        ipc_collect=lambda: None,
        reset_peak_memory_stats=lambda *a: None,
        max_memory_allocated=lambda *a: 0,
        OutOfMemoryError=type("OutOfMemoryError", (RuntimeError,), {}),
    )
    return t


def _make_fake_cv2():
    c = types.ModuleType("cv2")
    c.IMWRITE_WEBP_QUALITY = 1
    c.COLOR_RGB2LAB = 1
    c.COLOR_LAB2RGB = 2
    c.COLOR_RGBA2BGRA = 3
    c.COLOR_RGB2BGR = 4
    c.cvtColor = lambda arr, code: arr
    c.GaussianBlur = lambda arr, ksize, sigmaX=1.0: arr
    c.addWeighted = lambda a, alpha, b, beta, gamma: a
    c.imencode = lambda ext, img, params: (True, np.frombuffer(b"RIFFwebp", dtype=np.uint8))
    return c


def _make_fake_gradio():
    gr = types.ModuleType("gradio")
    gr.__version__ = "5.0.0"

    class Error(Exception):
        pass

    class Progress:
        def __call__(self, *a, **kw):
            return None

    gr.Error = Error
    gr.Progress = Progress
    gr.Blocks = type("Blocks", (), {})
    gr.update = lambda **kw: kw
    return gr


def load_studio_module(notebook, workspace_dir: Path):
    embedded = extract_embedded_sources(notebook)
    src = embedded["STUDIO_APP_SOURCE"]

    fake_torch = _make_fake_torch()
    fake_cv2 = _make_fake_cv2()
    fake_gr = _make_fake_gradio()
    fake_psutil = types.ModuleType("psutil")
    fake_psutil.virtual_memory = lambda: types.SimpleNamespace(used=2 * 1024**3, total=16 * 1024**3, available=12 * 1024**3)
    fake_psutil.pid_exists = lambda pid: False
    fake_req = types.ModuleType("requests")
    fake_req.get = mock.Mock()
    fake_req.post = mock.Mock()
    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.HfApi = mock.Mock()
    fake_hf.hf_hub_download = mock.Mock()
    fake_hf.snapshot_download = mock.Mock()

    patches = {
        "torch": fake_torch,
        "cv2": fake_cv2,
        "gradio": fake_gr,
        "psutil": fake_psutil,
        "requests": fake_req,
        "huggingface_hub": fake_hf,
    }
    mod = types.ModuleType("studio_app_test")
    with mock.patch.dict(sys.modules, patches), \
         mock.patch.dict(os.environ, {"UPSCALER_WORKSPACE_DIR": str(workspace_dir)}), \
         mock.patch("atexit.register"):
        exec(compile(src, "studio_app.py", "exec"), mod.__dict__)
    return mod, fake_torch, fake_gr


def load_worker_module(notebook):
    embedded = extract_embedded_sources(notebook)
    src = embedded["KANDINSKY_WORKER_SOURCE"]
    fake_torch = _make_fake_torch()
    fake_cv2 = _make_fake_cv2()
    fake_psutil = types.ModuleType("psutil")
    fake_psutil.virtual_memory = lambda: types.SimpleNamespace(available=12 * 1024**3)

    patches = {
        "torch": fake_torch,
        "cv2": fake_cv2,
        "psutil": fake_psutil,
    }
    mod = types.ModuleType("kandinsky_worker_test")
    old_argv = sys.argv
    try:
        sys.argv = ["kandinsky_worker.py", "--gpu", "0", "--port", "0"]
        with mock.patch.dict(sys.modules, patches):
            exec(compile(src, "kandinsky_worker.py", "exec"), mod.__dict__)
    finally:
        sys.argv = old_argv
    return mod


class UpscalerNotebookTests(unittest.TestCase):
    def setUp(self):
        self.nb = load_notebook()
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name) / "ws"
        self.ws.mkdir(parents=True, exist_ok=True)
        self.studio, self.fake_torch, self.fake_gr = load_studio_module(self.nb, self.ws)
        self.worker = load_worker_module(self.nb)

    def tearDown(self):
        self.tmp.cleanup()

    def test_notebook_and_embedded_sources_compile(self):
        self.assertEqual(len(self.nb["cells"]), 2)
        for i, cell in enumerate(self.nb["cells"]):
            self.assertEqual(cell["cell_type"], "code")
            self.assertEqual(cell.get("outputs"), [])
            self.assertIsNone(cell.get("execution_count"))
            compile(cell_source(cell), f"cell_{i}.py", "exec")
        embedded = extract_embedded_sources(self.nb)
        self.assertEqual(set(embedded.keys()), {"KANDINSKY_WORKER_SOURCE", "STUDIO_APP_SOURCE"})
        for name, code in embedded.items():
            compile(code, name, "exec")

    def test_cell0_hf_transfer_gate_and_core_versions(self):
        c0 = cell_source(self.nb["cells"][0])
        self.assertIn('if importlib.util.find_spec("hf_transfer") is not None else "0"', c0)
        for req in ('"transformers", "5.20.0"', '"huggingface-hub", "1.32.0"', '"safetensors", "0.8.0"', '"gguf", "0.19.0"', '"kandinsky-image-sr", "1.1.3"'):
            self.assertIn(req, c0)
        self.assertNotIn('urllib.request.Request(\n            "https://whl.natten.org/"', c0)

    def test_natten_installer_skips_fp16_and_parses_install_page(self):
        c0 = cell_source(self.nb["cells"][0])
        tree = ast.parse(c0)
        wanted = {"_parse_version_tuple", "_find_natten_specs", "_try_install_exact_natten_wheel"}
        ns = {
            "Dict": dict, "List": list, "Tuple": tuple, "re": __import__("re"),
            "urllib": __import__("urllib.request"), "sys": sys, "subprocess": __import__("subprocess"),
            "importlib": importlib, "hw": {"cuda_available": True, "bf16_ok": False, "sm_tag": "sm_75"},
            "_NATTEN_KNOWN_VERSIONS": {(2, 12): ["0.21.7"]},
            "_dist_installed": lambda name: False,
            "_verify_natten_backend": lambda: True,
        }
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in wanted:
                mod = ast.Module(body=[node], type_ignores=[])
                exec(compile(mod, "cell0_natten.py", "exec"), ns)

        # Skips immediately on T4 FP16 without touching network or pip
        with mock.patch.object(ns["urllib"].request, "urlopen") as uo, mock.patch.object(ns["subprocess"], "run") as sr:
            self.assertFalse(ns["_try_install_exact_natten_wheel"]("2.12.0+cu126", "12.6"))
            uo.assert_not_called()
            sr.assert_not_called()

        # Parses natten.org/install/ HTML and sorts 0.21.10 ahead of 0.21.6
        fake_html = (
            "<code>pip install natten==0.21.6+torch2120cu126 -f https://whl.natten.org</code>"
            "<code>pip install natten==0.21.10+torch2120cu126 -f https://whl.natten.org</code>"
            "<code>pip install natten==0.21.10+torch2120cu130 -f https://whl.natten.org</code>"
        ).encode("utf-8")

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return fake_html

        with mock.patch.object(ns["urllib"].request, "urlopen", return_value=_Resp()):
            specs = ns["_find_natten_specs"]("2.12.0+cu126", "12.6")
        self.assertEqual(specs[0], "0.21.10+torch2120cu126")
        self.assertNotIn("0.21.10+torch2120cu130", specs)

    def test_baked_timesteps_in_sync_and_snapping(self):
        self.assertEqual(self.studio.BAKED_TIMESTEPS, self.worker.BAKED_TIMESTEPS)
        self.assertEqual(len(self.studio.BAKED_TIMESTEPS), 26)
        self.assertEqual(self.studio.ONE_STEP_T_RANGES, self.worker.ONE_STEP_T_RANGES)

        # Invalid mid-range value snaps to nearest baked timestep
        snapped, changed = self.studio.snap_to_baked_timestep(0.145, 2)
        self.assertEqual(snapped, 0.15)
        self.assertTrue(changed)

        # Exact 4x half-thousandth values preserved
        snapped4, changed4 = self.studio.snap_to_baked_timestep(0.1885, 4)
        self.assertEqual(snapped4, 0.1885)
        self.assertFalse(changed4)

        # Dynamic pipe.transformer.config.baked_timesteps honored
        fake_pipe = types.SimpleNamespace(transformer=types.SimpleNamespace(config=types.SimpleNamespace(baked_timesteps=[0.1, 0.2])))
        self.assertEqual(self.worker.snap_to_baked_timestep(0.19, 2, fake_pipe), (0.2, True))

        # Slider allows selecting 0.1885 / 0.2255
        self.assertIn("step=0.0005", extract_embedded_sources(self.nb)["STUDIO_APP_SOURCE"])

    def test_zip_extraction_blocks_traversal_and_sibling_prefix(self):
        zpath = self.ws / "test.zip"
        dest = self.ws / "zip_ab"
        sibling = self.ws / "zip_ab2"
        dest.mkdir()
        sibling.mkdir()
        with zipfile.ZipFile(zpath, "w") as zf:
            buf = io.BytesIO()
            Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, format="PNG")
            zf.writestr("good.png", buf.getvalue())
            zf.writestr("../zip_ab2/evil.png", buf.getvalue())
            zf.writestr("__MACOSX/._good.png", buf.getvalue())
            zf.writestr("scan.tiff", buf.getvalue())
            zf.writestr("notes.txt", b"ignored")

        extracted = self.studio._safe_extract_zip(zpath, dest)
        names = [p.name for p in extracted]
        self.assertEqual(len(extracted), 3)  # good.png, evil.png sanitized flat into dest, scan.tiff
        for p in extracted:
            self.assertTrue(p.resolve().is_relative_to(dest.resolve()))
        self.assertFalse(list(sibling.iterdir()))
        self.assertTrue(any(n.endswith(".tiff") for n in names))

    def test_exif_transpose_and_icc_profile_preserved(self):
        img = Image.new("RGB", (20, 10), (255, 0, 0))
        exif = Image.Exif()
        exif[274] = 6  # Rotate 90 CW -> (10, 20)
        img.info["exif"] = exif.tobytes()
        img.info["icc_profile"] = b"fake-icc-profile"
        seen = {}

        def fake_pipe(inp, **kw):
            seen["size"] = inp.size
            seen["icc"] = inp.info.get("icc_profile")
            return types.SimpleNamespace(images=[Image.new("RGB", (inp.width * 2, inp.height * 2), (0, 255, 0))])

        mgr = self.studio.StudioManager()
        mgr.pipe = fake_pipe
        mgr.active_backend_note = "4B | FP16"
        params = self.studio._collect_params("2x Upscale", 4, "0.25", False, 0.15, "FLUX", False, 4096, False, 0.0)
        before, after, *_ = mgr.run_single_loaded(img, params)
        self.assertEqual(seen["size"], (10, 20))
        self.assertEqual(seen["icc"], b"fake-icc-profile")
        self.assertEqual(after.size, (20, 40))
        self.assertEqual(before.size, (20, 40))

    def test_taef1_failure_keeps_flux_vae_and_restore_uses_register_modules(self):
        orig_vae = mock.Mock()
        orig_vae.to = mock.Mock(return_value=orig_vae)
        registered = []

        class FakePipe:
            def __init__(self):
                self.vae = orig_vae

            def use_taef1(self):
                raise RuntimeError("offline")

            def register_modules(self, **kw):
                registered.append(kw)
                for k, v in kw.items():
                    setattr(self, k, v)

        for mod in (self.studio, self.worker):
            state = mod.StudioManager() if mod is self.studio else mod.WorkerState()
            pipe = FakePipe()
            state.pipe = pipe
            state._enable_taef1_with_cache()
            self.assertFalse(state.use_taef1)
            self.assertIs(pipe.vae, orig_vae)

            # Successful restore calls register_modules
            state.orig_vae = orig_vae
            state.orig_vae_id = id(orig_vae)
            pipe.vae = mock.Mock()
            state.use_taef1 = True
            self.assertTrue(state._restore_orig_vae())
            self.assertFalse(state.use_taef1)
            self.assertIs(pipe.vae, orig_vae)
        self.assertEqual(len(registered), 2)

    def test_status_banner_and_savings_badge_escape_html(self):
        mgr = self.studio.StudioManager()
        mgr.active_slot = "kandinsky_4b"
        mgr.active_backend_note = "<script>alert(1)</script>"
        orig_name = self.studio.MODEL_REGISTRY["kandinsky_4b"]["local_filename"]
        try:
            self.studio.MODEL_REGISTRY["kandinsky_4b"]["local_filename"] = "bad<img src=x>.gguf"
            html_out = mgr.status_banner_html("kandinsky_4b")
        finally:
            self.studio.MODEL_REGISTRY["kandinsky_4b"]["local_filename"] = orig_name
        self.assertNotIn("<script>", html_out)
        self.assertNotIn("<img src=x>", html_out)
        self.assertIn("&lt;script&gt;", html_out)
        badge = self.studio.build_savings_badge_html(1000, 200, "webp", 90)
        self.assertIn("80.0% smaller", badge)

    def test_png_link_or_copy_and_instant_convert_preserves_raw_png(self):
        raw_png = self.studio.SINGLE_OUT_DIR / "_latest_uncompressed.png"
        Image.new("RGB", (16, 16), (12, 34, 56)).save(raw_png, format="PNG")
        out_png = self.studio.SINGLE_OUT_DIR / "out.png"
        self.studio._link_or_copy(raw_png, out_png)
        self.assertTrue(out_png.is_file())
        self.assertEqual(out_png.stat().st_size, raw_png.stat().st_size)

        cache = {
            "raw_png_path": str(raw_png),
            "raw_png_bytes": int(raw_png.stat().st_size),
            "model_stem": "m",
            "model_filename": "m.gguf",
            "param_tag": "x2_c4",
            "in_w": 8, "in_h": 8, "out_w": 16, "out_h": 16,
            "infer_sec": 0.1, "peak_vram_gb": 1.0, "backend_note": "ok",
            "exported_paths": [str(out_png)],
        }
        # Convert to WebP (removes out.png, keeps _latest_uncompressed.png)
        _, _, dl_webp, _, cache = self.studio._on_single_instant_convert(
            "WebP (Custom)", True, self.studio.WEBP_QUALITY_CHOICES[0], cache
        )
        self.assertTrue(Path(dl_webp).suffix == ".webp")
        self.assertTrue(raw_png.is_file())
        self.assertFalse(out_png.exists())

        # Convert back to PNG (still zero GPU recompute, keeps raw_png intact)
        _, _, dl_png, _, _ = self.studio._on_single_instant_convert(
            "PNG (Lossless)", False, self.studio.WEBP_QUALITY_CHOICES[0], cache
        )
        self.assertTrue(Path(dl_png).is_file())
        self.assertTrue(raw_png.is_file())

    def test_worker_client_handles_non_json_http_error(self):
        client = self.studio.GPUWorkerClient(0)
        client.port = 12345
        client.start = mock.Mock()
        bad_resp = types.SimpleNamespace(status_code=500, text="<html>Internal Error</html>", json=mock.Mock(side_effect=ValueError("no json")))
        with mock.patch.object(self.studio.requests, "post", return_value=bad_resp):
            with self.assertRaisesRegex(RuntimeError, "non-JSON HTTP 500"):
                client.load_model(self.studio.MODEL_REGISTRY["kandinsky_4b"], False, False)
            with self.assertRaisesRegex(RuntimeError, "non-JSON HTTP 500"):
                client.upscale_file({})

    def test_batch_single_gpu_loads_once_handles_all_fail_prunes_thumbs_and_caps_gallery(self):
        s = self.studio
        # Create 5 stale thumbnail dirs -> keep only latest 3 after batch
        for i in range(5):
            d = s.THUMBS_OUT_DIR / f"run_old_{i}"
            d.mkdir(parents=True, exist_ok=True)
            os.utime(d, (1000 + i * 10, 1000 + i * 10))

        img_dir = self.ws / "imgs"
        img_dir.mkdir()
        p1 = img_dir / "a.png"
        Image.new("RGB", (8, 8), (20, 40, 60)).save(p1)

        with mock.patch.object(s.MANAGER, "ensure_batch_workers", return_value=[0]) as ebw, \
             mock.patch.object(s.MANAGER, "run_single") as rs, \
             mock.patch.object(s.MANAGER, "run_single_loaded", side_effect=RuntimeError("boom")):
            _, summary_fail, zip_out, gallery, rows = s._on_batch_run(
                None, str(img_dir), s.DROPDOWN_CHOICES[0], "2x Upscale", 4, s.KANDINSKY_OVERLAP_CHOICES[0],
                False, 0.15, s.KANDINSKY_VAE_CHOICES[0], False, 4096, False, 0.0,
                False, "PNG (Lossless)", False, s.WEBP_QUALITY_CHOICES[0],
            )
            ebw.assert_called_once()
            rs.assert_not_called()
            self.assertIsNone(zip_out)
            self.assertIn("Batch Failed", summary_fail)
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(gallery), 0)
            remaining = [p.name for p in s.THUMBS_OUT_DIR.iterdir() if p.is_dir() and p.name.startswith("run_")]
            self.assertLessEqual(len(remaining), 3)

        # Gallery cap = 100 while ZIP contains all 105 outputs
        big_dir = self.ws / "big"
        big_dir.mkdir()
        for i in range(105):
            Image.new("RGB", (4, 4), (i % 255, 10, 20)).save(big_dir / f"im_{i:03d}.png")

        def fake_loaded(src_img, params):
            out = Image.new("RGB", (8, 8), (10, 20, 30))
            return out, out, 0.01, 0.1, "ok"

        with mock.patch.object(s.MANAGER, "ensure_batch_workers", return_value=[0]), \
             mock.patch.object(s.MANAGER, "run_single_loaded", side_effect=fake_loaded):
            _, summary_ok, zip_path, gallery, rows = s._on_batch_run(
                None, str(big_dir), s.DROPDOWN_CHOICES[0], "2x Upscale", 4, s.KANDINSKY_OVERLAP_CHOICES[0],
                False, 0.15, s.KANDINSKY_VAE_CHOICES[0], False, 4096, False, 0.0,
                False, "PNG (Lossless)", False, s.WEBP_QUALITY_CHOICES[0],
            )
            self.assertEqual(len(rows), 105)
            self.assertEqual(len(gallery), 100)
            self.assertIn("Showing first 100/105 previews", summary_ok)
            with zipfile.ZipFile(zip_path, "r") as zf:
                self.assertEqual(len(zf.namelist()), 105)

    def test_batch_multi_gpu_requeues_when_worker_dies(self):
        s = self.studio
        img_dir = self.ws / "mg"
        img_dir.mkdir()
        for i in range(4):
            Image.new("RGB", (4, 4), (i * 50, 20, 40)).save(img_dir / f"f_{i}.png")

        class FakeWorker:
            def __init__(self, gid, die_on_first=False):
                self.gid = gid
                self.alive = True
                self.die_on_first = die_on_first
                self.calls = 0

            def is_healthy(self):
                return self.alive

            def upscale_file(self, payload):
                self.calls += 1
                if self.die_on_first and self.calls == 1:
                    self.alive = False
                    raise ConnectionError("worker crashed")
                out = Path(payload["output_path"])
                Image.new("RGB", (8, 8), (0, 128, 255)).save(out)
                if payload.get("thumb_path"):
                    Image.new("RGB", (8, 8), (0, 128, 255)).save(payload["thumb_path"], format="JPEG")
                return {
                    "in_w": 4, "in_h": 4, "out_w": 8, "out_h": 8,
                    "file_bytes": out.stat().st_size, "raw_bitmap_bytes": 8 * 8 * 3,
                }

        w0 = FakeWorker(0, die_on_first=False)
        w1 = FakeWorker(1, die_on_first=True)
        with mock.patch.object(s, "MULTI_GPU", True), \
             mock.patch.dict(s.MANAGER.workers, {0: w0, 1: w1}, clear=True), \
             mock.patch.object(s.MANAGER, "ensure_batch_workers", return_value=[0, 1]):
            _, summary, zip_path, gallery, rows = s._on_batch_run(
                None, str(img_dir), s.DROPDOWN_CHOICES[0], "2x Upscale", 4, s.KANDINSKY_OVERLAP_CHOICES[0],
                False, 0.15, s.KANDINSKY_VAE_CHOICES[0], False, 4096, False, 0.0,
                True, "PNG (Lossless)", False, s.WEBP_QUALITY_CHOICES[0],
            )
            self.assertIn("Succeeded:** `4/4`", summary)
            self.assertEqual(len(rows), 4)
            self.assertEqual(len(gallery), 4)
            with zipfile.ZipFile(zip_path, "r") as zf:
                self.assertEqual(len(zf.namelist()), 4)


if __name__ == "__main__":
    unittest.main()
