"""Offline checks for the self-contained Colab v2 notebook (no GPU or model downloads)."""
import ast
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

from PIL import Image

NOTEBOOK = Path(__file__).resolve().parents[1] / 'Qwen_Image_2_1_v2.ipynb'


def load_notebook():
    return json.loads(NOTEBOOK.read_text(encoding='utf-8'))


def source(cell):
    return ''.join(cell['source'])


def make_utils(notebook):
    setup = next(source(c) for c in notebook['cells'] if source(c).startswith('# @title 1.'))
    line = next(line for line in setup.splitlines() if line.startswith('SHARED_UTILS_CODE = '))
    code = ast.literal_eval(line.split(' = ', 1)[1])
    module = types.ModuleType('qwen_studio_utils')
    exec(compile(code, 'qwen_studio_utils.py', 'exec'), module.__dict__)
    return module


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.nb = load_notebook()
        self.utils = make_utils(self.nb)

    def test_notebook_and_embedded_sources_compile(self):
        for cell in self.nb['cells']:
            if cell['cell_type'] != 'code':
                continue
            code = source(cell)
            # Colab shell escapes are not Python syntax, but the remaining source is.
            code = '\n'.join(line for line in code.splitlines() if not line.startswith('!'))
            compile(code, 'cell', 'exec')
        titles = [source(cell).splitlines()[0] for cell in self.nb['cells']]
        self.assertFalse(any('Text-to-Image Generation' in title for title in titles))
        self.assertTrue(any('Multi-Image Editing' in title for title in titles))

    def test_civitai_resolver_and_auth_redirect_safety(self):
        u = self.utils
        # 1. Model URL prefers Qwen version over non-Qwen version and strips Authorization across R2 redirect
        api_resp = types.SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: {
                'modelVersions': [
                    {'id': 111, 'baseModel': 'Flux.1 D', 'files': [{'name': 'flux.safetensors', 'primary': True, 'downloadUrl': 'https://civitai.com/api/download/models/111'}]},
                    {'id': 222, 'baseModel': 'Qwen Image 2.1', 'files': [{'name': 'qwen.safetensors', 'primary': True, 'downloadUrl': 'https://civitai.com/api/download/models/222'}]},
                ]
            },
        )
        class _CtxResp:
            def __init__(self, status_code, headers):
                self.status_code = status_code
                self.headers = headers
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        redir_resp = _CtxResp(307, {'Location': 'https://r2.example.invalid/signed.safetensors?sig=abc'})
        with mock.patch.object(u.requests, 'get', side_effect=[api_resp, redir_resp]) as g:
            dl_url, hdrs, flags = u._resolve_civitai_download_url(
                'https://civitai.com/models/2984825/qwen-image-21-manga-to-real-people-v1',
                'tok_secret',
                {'User-Agent': 'Mozilla/5.0'},
                [],
            )
        self.assertEqual(dl_url, 'https://r2.example.invalid/signed.safetensors?sig=abc')
        self.assertNotIn('Authorization', hdrs)
        self.assertFalse(any('Authorization' in f for f in flags))
        self.assertIn('token=tok_secret', g.call_args_list[1].args[0])

        # 2. Login redirect & HTML 200 gate raise actionable CIVITAI_TOKEN errors
        login_resp = _CtxResp(302, {'Location': 'https://civitai.com/login?returnUrl=/x'})
        with mock.patch.object(u.requests, 'get', return_value=login_resp):
            with self.assertRaisesRegex(RuntimeError, 'CIVITAI_TOKEN'):
                u._resolve_civitai_download_url('https://civitai.com/api/download/models/3374264', '', {'User-Agent': 'Mozilla/5.0'}, [])

        html_resp = _CtxResp(200, {'Content-Type': 'text/html; charset=utf-8'})
        with mock.patch.object(u.requests, 'get', return_value=html_resp):
            with self.assertRaisesRegex(RuntimeError, 'CIVITAI_TOKEN'):
                u._resolve_civitai_download_url('https://civitai.com/api/download/models/3374264', '', {'User-Agent': 'Mozilla/5.0'}, [])

    def test_anivive_manga2real_morereal_strengths_prompts_and_clip_probe(self):
        import struct
        u = self.utils
        self.assertEqual(u.resolve_lora_selection('AniVive (Anime to Photo)'), u.ANIVIVE_LORA_FILE)
        self.assertEqual(u.resolve_lora_selection('Manga to Real People V1 (CivitAI)'), u.CIVIT_MANGA2REAL_LORA_FILE)
        self.assertEqual(u.resolve_lora_selection('MoreReal (CivitAI · NO8D)'), u.CIVIT_MOREREAL_LORA_FILE)

        # -1 automatic strengths & default prompts/triggers
        ani = u.collect_active_loras([('AniVive (Anime to Photo)', '', -1)])
        self.assertEqual(ani[0]['strength_model'], 0.85)
        self.assertTrue(u.add_lora_triggers('', ani).startswith('Transform the image to a realistic photo'))
        self.assertTrue(u.add_lora_triggers(u.DEFAULT_EDIT_PROMPT, ani).startswith('Transform the image to a realistic photo'))

        manga = u.collect_active_loras([('Manga to Real People V1 (CivitAI)', '', -1)])
        self.assertEqual(manga[0]['strength_model'], 1.0)
        self.assertIn('manga or anime character', u.add_lora_triggers('', manga))
        self.assertEqual(u.add_lora_triggers('custom manga prompt', manga), 'custom manga prompt')
        self.assertTrue(any('Manga to Real People V1' in w for w in u.check_lora_compatibility_warnings(manga, cfg=1.0)))

        more = u.collect_active_loras([('MoreReal (CivitAI · NO8D)', '', -1)])
        self.assertEqual(more[0]['strength_model'], 0.8)
        self.assertIn('photorealistic', u.add_lora_triggers('', more).lower())
        self.assertIn('photorealistic', u.add_lora_triggers('keep outfit', more).lower())

        # Header CLIP key probe drives LoraLoaderModelOnly vs LoraLoader dynamically
        with tempfile.TemporaryDirectory() as tmp:
            p_mo = Path(tmp) / 'mo.safetensors'
            hdr_mo = json.dumps({'diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight': {'dtype': 'F16', 'shape': [1], 'data_offsets': [0, 2]}}).encode()
            p_mo.write_bytes(struct.pack('<Q', len(hdr_mo)) + hdr_mo + b'00')
            self.assertFalse(u.safetensors_has_clip_keys(str(p_mo)))
            self.assertTrue(u.is_model_only_lora_filename('unknown_mo.safetensors', str(p_mo)))

            p_clip = Path(tmp) / 'clip.safetensors'
            hdr_clip = json.dumps({'lora_te_layers_0.lora_down.weight': {'dtype': 'F16', 'shape': [1], 'data_offsets': [0, 2]}}).encode()
            p_clip.write_bytes(struct.pack('<Q', len(hdr_clip)) + hdr_clip + b'00')
            self.assertTrue(u.safetensors_has_clip_keys(str(p_clip)))
            self.assertFalse(u.is_model_only_lora_filename('unknown_clip.safetensors', str(p_clip)))

            # Fallback when CivitAI file is not yet on disk keeps LoraLoader (safe)
            self.assertFalse(u.is_model_only_lora_filename(u.CIVIT_MANGA2REAL_LORA_FILE, str(Path(tmp) / 'missing.safetensors')))
            self.assertFalse(u.is_model_only_lora_filename(u.CIVIT_MOREREAL_LORA_FILE, str(Path(tmp) / 'missing.safetensors')))

    def test_default_strengths_and_overrides(self):
        u = self.utils
        expected = {u.DMD2_2STEP_LORA_FILE: 1.0, u.DETAIL_ENHANCER_LORA_FILE: 1.0,
                    u.PRUNA_V02_6STEP_LORA_FILE: 1.0, u.ANYTHING2REAL_LORA_FILE: 0.8,
                    u.ANIVIVE_LORA_FILE: 0.85, u.CIVIT_MANGA2REAL_LORA_FILE: 1.0,
                    u.CIVIT_MOREREAL_LORA_FILE: 0.8, u.RESTORE_LORA_FILE: 0.7,
                    u.CONSISTENCY_LORA_FILE: 0.8, u.EXPOSURE_LORA_FILE: 0.8, u.BFS_HEAD_LORA_FILE: 1.0,
                    u.OMNI_V02_LORA_FILE: 1.0}
        for name, value in expected.items():
            active = u.collect_active_loras([(name, '', -1)])
            self.assertEqual(active[0]['strength_model'], value)
            self.assertEqual(active[0]['strength_clip'], value)
            self.assertEqual(u.collect_active_loras([(name, '', 0.55)])[0]['strength_model'], 0.55)
            self.assertEqual(u.collect_active_loras([(name, '', 0)]), [])
        self.assertEqual(u.collect_active_loras([('Custom (Enter filename below)', 'my.safetensors', -1)])[0]['strength_model'], 1.0)
        with self.assertRaises(ValueError):
            u.collect_active_loras([(u.RESTORE_LORA_FILE, '', -0.5)])

    def test_drive_storage_links_and_prevents_data_loss(self):
        u = self.utils
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / 'engine'
            output = Path(tmp) / 'output'
            root = Path(tmp) / 'drive'
            for sub in ('diffusion_models', 'text_encoders', 'vae', 'loras'):
                (engine / 'models' / sub).mkdir(parents=True)
            (engine / 'models' / 'loras' / 'put_loras_here').touch()
            output.mkdir()
            u.configure_drive_storage(str(engine), str(output), str(root), True, True)
            self.assertTrue((engine / 'models' / 'loras').is_symlink())
            (engine / 'models' / 'loras' / 'new.safetensors').write_bytes(b'test')
            self.assertEqual((root / 'models' / 'loras' / 'new.safetensors').read_bytes(), b'test')
            (output / 'result.png').write_bytes(b'image')
            self.assertEqual((root / 'output' / 'result.png').read_bytes(), b'image')
            u.configure_drive_storage(str(engine), str(output), str(root), True, True)
            with self.assertRaisesRegex(RuntimeError, 'linked elsewhere'):
                u.configure_drive_storage(str(engine), str(output), str(root / 'other'), True, True)
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / 'engine'; output = Path(tmp) / 'output'; root = Path(tmp) / 'drive'
            for sub in ('diffusion_models', 'text_encoders', 'vae', 'loras'):
                (engine / 'models' / sub).mkdir(parents=True)
            important = engine / 'models' / 'vae' / 'existing.safetensors'; important.write_bytes(b'data')
            with self.assertRaisesRegex(RuntimeError, 'contains existing files'):
                u.configure_drive_storage(str(engine), str(output), str(root), True, True)
            self.assertEqual(important.read_bytes(), b'data')
            self.assertFalse((engine / 'models' / 'diffusion_models').is_symlink())

    def test_drive_model_download_uses_sequential_stream(self):
        u = self.utils
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(u, 'is_drive_storage', return_value=True), \
             mock.patch.object(u, 'stream_download') as stream, \
             mock.patch.object(u.subprocess, 'run') as aria, \
             mock.patch.object(u, 'verify_safetensors_file', side_effect=[(False, 0, 'missing'), (True, 2, 'ok'), (True, 2, 'ok')]):
            u.download_lora_multisource('https://huggingface.co/user/model/resolve/main/a.safetensors', tmp, 'a.safetensors')
            stream.assert_called_once()
            aria.assert_not_called()

    def test_base_download_streams_directly_to_drive(self):
        import subprocess
        setup = next(source(c) for c in self.nb['cells'] if source(c).startswith('# @title 1.'))
        tree = ast.parse(setup)
        func = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'foolproof_download')
        module = ast.fix_missing_locations(ast.Module(body=[func], type_ignores=[]))
        stream = mock.Mock()
        verify = mock.Mock(side_effect=[(False, 0, 'missing'), (True, 7000, 'ok')])
        env = {'os': os, 'subprocess': subprocess, 'time': __import__('time'),
               'is_drive_storage': lambda p: True, 'stream_download': stream, 'verify_safetensors_file': verify}
        exec(compile(module, 'setup_function', 'exec'), env)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(subprocess, 'run') as aria:
            result = env['foolproof_download']('https://example.com/model', tmp, 'model.safetensors')
            self.assertEqual(result, ('downloaded', 7000))
            stream.assert_called_once_with('https://example.com/model', os.path.join(tmp, 'model.safetensors'))
            aria.assert_not_called()

    def test_drive_storage_allows_mount_only_and_refuses_silent_switch(self):
        u = self.utils
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / 'engine'; output = Path(tmp) / 'output'; root = Path(tmp) / 'drive'
            u.configure_drive_storage(str(engine), str(output), str(root), False, False)
            self.assertFalse(root.exists())
            u.configure_drive_storage(str(engine), str(output), str(root), True, True)
            with mock.patch.object(u, 'is_drive_storage', return_value=True):
                with self.assertRaisesRegex(RuntimeError, 'fresh runtime'):
                    u.configure_drive_storage(str(engine), str(output), None, False, False)
            self.assertTrue((engine / 'models' / 'loras').is_symlink())
            self.assertTrue(output.is_symlink())

    def test_trigger_insertion_and_four_slot_chain(self):
        u = self.utils
        names = [u.RESTORE_LORA_FILE, u.CIVIT_MOREREAL_LORA_FILE, u.EXPOSURE_LORA_FILE, u.CONSISTENCY_LORA_FILE]
        active = u.collect_active_loras([(name, '', 0.8) for name in names])
        prompt = u.add_lora_triggers('A PHOTOREALISTIC portrait', active)
        self.assertEqual(prompt.lower().count('photorealistic'), 1)
        self.assertIn('Transform the image with balanced neutral exposure', prompt)
        self.assertEqual(u.add_lora_triggers(prompt, active), prompt)
        self.assertEqual(u.add_lora_triggers('plain', active, False), 'plain')
        zero = u.collect_active_loras([(u.EXPOSURE_LORA_FILE, '', 0)])
        self.assertEqual(u.add_lora_triggers('plain', zero), 'plain')
        wf = {}
        model, clip = u.build_lora_chain(wf, active, ['unet', 0], ['clip', 0], check_disk=False)
        self.assertEqual(model, ['lora_loader_4', 0])
        self.assertEqual(wf['lora_loader_1']['class_type'], 'LoraLoaderModelOnly')
        self.assertEqual(wf['lora_loader_3']['class_type'], 'LoraLoaderModelOnly')
        self.assertEqual(wf['lora_loader_4']['class_type'], 'LoraLoaderModelOnly')
        # Unknown CivitAI file not yet on disk uses LoraLoader safely (until header probe checks it on disk)
        self.assertEqual(wf['lora_loader_2']['class_type'], 'LoraLoader')
        self.assertEqual(clip, ['lora_loader_2', 1])
        for i in range(2, 5):
            self.assertEqual(wf[f'lora_loader_{i}']['inputs']['model'], [f'lora_loader_{i-1}', 0])
        with self.assertRaisesRegex(ValueError, 'more than once'):
            u.collect_active_loras([(names[0], '', 1), (names[0], '', 1)])
        with self.assertRaisesRegex(ValueError, 'either Lightning or Viggle'):
            u.collect_active_loras([(u.LIGHTNING_LORA_FILE, '', 1), (u.VIGGLE_TURBO_UNET_FILE, '', 1)])
        with self.assertRaisesRegex(ValueError, 'custom LoRA'):
            u.collect_active_loras([('Custom (Enter filename below)', '', 1)])

    def test_safetensors_validation_rejects_truncated_data(self):
        import struct
        u = self.utils
        header = json.dumps({'weight': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]}}).encode()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'weights.safetensors'
            path.write_bytes(struct.pack('<Q', len(header)) + header + b'1234')
            self.assertTrue(u.verify_safetensors_file(str(path), 0)[0])
            path.write_bytes(path.read_bytes()[:-1])
            self.assertFalse(u.verify_safetensors_file(str(path), 0)[0])

    def test_new_presets_are_available_in_all_four_slots(self):
        u = self.utils
        for cell in [c for c in self.nb['cells'] if source(c).startswith(('# @title 5.', '# @title 6.', '# @title 6B.'))]:
            src = source(cell)
            for slot in ('primary', 'secondary', 'tertiary', 'quaternary'):
                row = next(line for line in src.splitlines() if line.startswith(slot + '_lora = '))
                options = json.loads(row.split('# @param ', 1)[1])
                resolved = {u.resolve_lora_selection(opt) for opt in options if opt not in ('None', 'Custom (Enter filename below)')}
                for name in (u.ANYTHING2REAL_LORA_FILE, u.ANIVIVE_LORA_FILE, u.CIVIT_MANGA2REAL_LORA_FILE,
                             u.CIVIT_MOREREAL_LORA_FILE, u.DETAIL_ENHANCER_LORA_FILE, u.DMD2_2STEP_LORA_FILE,
                             u.PRUNA_V02_6STEP_LORA_FILE, u.RESTORE_LORA_FILE, u.EXPOSURE_LORA_FILE,
                             u.CONSISTENCY_LORA_FILE, u.OMNI_V02_LORA_FILE, u.BFS_HEAD_LORA_FILE):
                    self.assertIn(name, resolved)
                self.assertIn('Turbo: DMD2 V1.5 (2-Step)', options)
                self.assertIn('Turbo: PrunaAI v0.2 (6-Step)', options)
                self.assertIn('AniVive (Anime to Photo)', options)
                self.assertIn('Manga to Real People V1 (CivitAI)', options)
                self.assertIn('MoreReal (CivitAI · NO8D)', options)
            self.assertIn('add_lora_triggers(', src)
        cell2 = next(source(c) for c in self.nb['cells'] if source(c).startswith('# @title 2.'))
        self.assertIn('DMD2_2STEP_LORA_FILE', cell2)
        self.assertIn('DETAIL_ENHANCER_LORA_FILE', cell2)

    def test_dmd2_2step_default_settings_and_fixed_sigmas(self):
        u = self.utils
        reg = u.PRESET_LORA_REGISTRY[u.DMD2_2STEP_LORA_FILE]
        self.assertEqual(
            reg['url'],
            'https://huggingface.co/linoyts/Qwen-Image-2.1-DMD2-2steps/resolve/main/pytorch_lora_weights_v1_5.safetensors',
        )
        self.assertEqual(reg['steps'], 2)
        self.assertEqual(reg['cfg'], 1.0)
        self.assertEqual(reg['sampler'], 'euler')
        self.assertEqual(reg['nodes'], '1.0, 0.5')
        self.assertFalse(reg['use_dynamic_shifting'])

        active = u.collect_active_loras([(u.DMD2_2STEP_LORA_FILE, '', -1)])
        self.assertEqual(active[0]['strength_model'], 1.0)
        steps, cfg, sampler, accel = u.optimize_sampling_for_active_loras(active, 20, 2.5, 'heun', auto_optimize=True)
        self.assertEqual((steps, cfg, sampler), (2, 1.0, 'euler'))
        self.assertEqual(accel['mode'], 'dmd2_2step')
        self.assertEqual(accel['sigmas_nodes'], '1.0, 0.5')
        self.assertFalse(accel['use_dynamic_shifting'])
        self.assertEqual((accel['base_shift'], accel['max_shift']), (0.0, 0.0))

        # Even with auto_optimize=False, DMD2 2-step uses its 2-step fixed schedule and CFG=1.0
        steps2, cfg2, sampler2, _ = u.optimize_sampling_for_active_loras(active, 20, 2.5, 'heun', auto_optimize=False)
        self.assertEqual((steps2, cfg2, sampler2), (2, 1.0, 'euler'))

        wf = {
            'unet_loader': {'inputs': {}, 'class_type': 'UNETLoader'},
            'qwen_cache': {'inputs': {'model': ['unet_loader', 0]}, 'class_type': 'QwenImage21Cache'},
            'text_encode_edit': {'inputs': {'images.image_1': ['load_input_image', 0], 'negative_prompt': 'bad'}, 'class_type': 'TextEncodeQwenImage21'},
            'ksampler': {'inputs': {'seed': 777, 'steps': 2, 'positive': ['text_encode_edit', 0], 'latent_image': ['empty_latent', 0], 'model': ['qwen_cache', 0]}, 'class_type': 'KSampler'},
        }
        model, clip = u.build_lora_chain(wf, active, ['unet_loader', 0], ['clip_loader', 0], check_disk=False)
        wf['qwen_cache']['inputs']['model'] = model
        self.assertEqual(wf['lora_loader_1']['class_type'], 'LoraLoaderModelOnly')
        self.assertEqual(wf['lora_loader_1']['inputs']['strength_model'], 1.0)
        self.assertNotIn('strength_clip', wf['lora_loader_1']['inputs'])
        u.apply_acceleration_to_workflow(wf, active, steps=steps, cfg=cfg, sampler_name=sampler)
        self.assertNotIn('qwen_cache', wf)
        self.assertEqual(wf['text_encode_edit']['inputs']['negative_prompt'], '')
        self.assertEqual(wf['turbo_sigmas']['inputs']['nodes'], '1.0, 0.5')
        self.assertEqual(wf['turbo_sigmas']['inputs']['base_shift'], 0.0)
        self.assertEqual(wf['turbo_sigmas']['inputs']['max_shift'], 0.0)
        self.assertEqual(wf['ksampler']['class_type'], 'SamplerCustomAdvanced')
        self.assertEqual(wf['ksampler']['_meta']['scheduler'], 'dmd2_2step (2 steps)')
        self.assertEqual(u.format_active_loras_badge(active), '1 Active (⚡ DMD2 2-Step)')

        with self.assertRaisesRegex(ValueError, 'either Lightning or Viggle'):
            u.collect_active_loras([(u.DMD2_2STEP_LORA_FILE, '', 1), (u.LIGHTNING_LORA_FILE, '', 1)])
        with self.assertRaisesRegex(ValueError, 'either Lightning or Viggle'):
            u.collect_active_loras([(u.DMD2_2STEP_LORA_FILE, '', 1), (u.VIGGLE_TURBO_UNET_FILE, '', 1)])

    def test_custom_turbo_sigmas_node_fixed_and_shifted_schedules(self):
        u = self.utils
        fake_torch = types.ModuleType('torch')
        fake_torch.float32 = 'float32'
        fake_torch.Tensor = list
        fake_torch.tensor = lambda data, **kwargs: list(data)
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(u, 'get_engine_dir', return_value=tmp), \
             mock.patch.object(u.urllib.request, 'urlopen', side_effect=OSError('offline')), \
             mock.patch.dict(sys.modules, {'torch': fake_torch}):
            node_file = Path(tmp) / 'custom_nodes' / 'qwen_turbo_nodes.py'
            node_file.parent.mkdir(parents=True, exist_ok=True)
            node_file.write_text('# outdated content', encoding='utf-8')
            u.ensure_custom_nodes_installed()
            code = node_file.read_text(encoding='utf-8')
            self.assertIn('class QwenTurboSigmas', code)
            mod = types.ModuleType('qwen_turbo_nodes')
            exec(compile(code, str(node_file), 'exec'), mod.__dict__)
            node = mod.QwenTurboSigmas()
            # DMD2 2-Step: fixed sigmas [1.0, 0.5, 0.0] with no dynamic shifting (base_shift=0.0, max_shift=0.0)
            fixed_sigmas, = node.get_sigmas({'samples': None}, nodes='1.0, 0.5', base_shift=0.0, max_shift=0.0)
            self.assertEqual(fixed_sigmas, [1.0, 0.5, 0.0])
            # Lightning 4-Step: dynamic shifted sigmas (base_shift=0.5, max_shift=0.9)
            shifted_sigmas, = node.get_sigmas({'samples': None}, nodes='1.0, 0.75, 0.5, 0.25', base_shift=0.5, max_shift=0.9)
            self.assertEqual(len(shifted_sigmas), 5)
            self.assertEqual(shifted_sigmas[0], 1.0)
            self.assertEqual(shifted_sigmas[-1], 0.0)
            self.assertGreater(shifted_sigmas[2], 0.5)

    def test_detail_enhancer_default_prompt_and_dmd2_combo_in_cell5(self):
        u = self.utils
        expected_prompt = (
            'Enhance this image to high resolution with rich fine details. '
            'Sharpen textures and surfaces, add natural microdetails, and improve clarity '
            'and definition across the image while preserving the original composition, '
            'lighting, atmosphere, and visual style; preserve the original style.'
        )
        self.assertEqual(u.DETAIL_ENHANCER_DEFAULT_PROMPT, expected_prompt)
        self.assertEqual(
            u.PRESET_LORA_REGISTRY[u.DETAIL_ENHANCER_LORA_FILE]['url'],
            'https://huggingface.co/reverentelusarca/elusarcas-qwen-2.1-detail-enhancer-lora/resolve/main/elusarcas-qwen2-1-detailer-v1.safetensors',
        )

        # Selecting Detail Enhancer as primary LoRA in Cell 5 replaces the untouched Anything2Real default prompt
        cell = next(source(c) for c in self.nb['cells'] if source(c).startswith('# @title 5.'))
        cell = cell.replace(
            'primary_lora = "Anything2Real (HF)" # @param',
            f'primary_lora = "{u.DETAIL_ENHANCER_LORA_FILE}" # @param',
        )
        cell = cell.replace(
            'secondary_lora = "None" # @param',
            f'secondary_lora = "{u.DMD2_2STEP_LORA_FILE}" # @param',
        )
        img = Image.new('RGB', (100, 120))
        u.load_multiple_raw_images = lambda **kwargs: [('sample.png', img)]
        u.save_processed_image = lambda image, name, **kwargs: (name, 100, 120)
        u.ensure_loras_downloaded = lambda active: None
        u.purge_backend_memory = lambda **kwargs: None
        seen = []
        def generate(wf, title, w, h, seed, summary, **kwargs):
            seen.append((copy.deepcopy(wf), summary))
            return [img]
        generate.last_saved_paths = []
        u.execute_comfy_generation = generate
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(u, 'get_output_dir', return_value=tmp), \
             mock.patch.dict(sys.modules, {'qwen_studio_utils': u}):
            namespace = {}
            exec(compile(cell, 'detail_enhancer_dmd2', 'exec'), namespace)

        self.assertEqual(len(seen), 1)
        wf, summary = seen[0]
        self.assertEqual(wf['text_encode_edit']['inputs']['prompt'], expected_prompt)
        self.assertEqual(wf['lora_loader_1']['inputs']['lora_name'], u.DETAIL_ENHANCER_LORA_FILE)
        self.assertEqual(wf['lora_loader_1']['inputs']['strength_model'], 1.0)
        self.assertEqual(wf['lora_loader_2']['class_type'], 'LoraLoaderModelOnly')
        self.assertEqual(wf['lora_loader_2']['inputs']['lora_name'], u.DMD2_2STEP_LORA_FILE)
        self.assertEqual(wf['lora_loader_2']['inputs']['strength_model'], 1.0)
        self.assertNotIn('strength_clip', wf['lora_loader_2']['inputs'])
        self.assertEqual(wf['turbo_sigmas']['inputs']['nodes'], '1.0, 0.5')
        self.assertEqual(wf['turbo_sigmas']['inputs']['base_shift'], 0.0)
        self.assertEqual(wf['turbo_sigmas']['inputs']['max_shift'], 0.0)
        self.assertIn('DMD2 2-Step', summary)

    def test_headswap_four_slots_and_inheritance(self):
        u = self.utils
        img = Image.new('RGB', (100, 100))
        u.load_raw_image = lambda **kwargs: img
        u.display_comparison_preview = lambda *args, **kwargs: None
        u.save_processed_image = lambda img, name, **kwargs: (name, 100, 100)
        u.save_cell6_config = lambda cfg: None
        u.ensure_loras_downloaded = lambda loras: None
        seen = []
        u.execute_comfy_generation = lambda wf, *args, **kwargs: seen.append(copy.deepcopy(wf))
        head = next(source(c) for c in self.nb['cells'] if source(c).startswith('# @title 6.'))
        head = head.replace('seed = -1 # @param', 'seed = 123 # @param')
        head = head.replace('tertiary_lora = "None" # @param', f'tertiary_lora = "{u.EXPOSURE_LORA_FILE}" # @param')
        head = head.replace('quaternary_lora = "None" # @param', f'quaternary_lora = "{u.ANIVIVE_LORA_FILE}" # @param')
        with mock.patch.dict(sys.modules, {'qwen_studio_utils': u}):
            namespace = {}
            exec(compile(head, 'head', 'exec'), namespace)
        wf = seen[0]
        prompt = wf['text_encode_head']['inputs']['prompt']
        self.assertIn('Transform the image with balanced neutral exposure', prompt)
        self.assertIn('Transform the image to a realistic photo', prompt)
        self.assertEqual(prompt.count('head_swap:'), 1)
        self.assertIn('lora_loader_3', wf)
        self.assertEqual(wf['lora_loader_2']['inputs']['strength_model'], 0.8)
        self.assertEqual(wf['lora_loader_3']['inputs']['strength_model'], 0.85)
        cfg = namespace['_CELL6_LAST_CONFIG']
        self.assertEqual(cfg['tertiary_lora'], u.EXPOSURE_LORA_FILE)
        self.assertEqual(cfg['quaternary_lora'], u.ANIVIVE_LORA_FILE)
        u.load_or_reuse_reference_image = lambda **kwargs: img
        u.load_multiple_raw_images = lambda **kwargs: [('target', img)]
        captured = []
        u.execute_batch_head_swap_6b = lambda **kwargs: captured.append(kwargs)
        with mock.patch.dict(sys.modules, {'qwen_studio_utils': u}):
            exec(compile(next(source(c) for c in self.nb['cells'] if source(c).startswith('# @title 6B.')), 'head_batch', 'exec'), namespace)
        batch = captured[0]
        self.assertEqual(batch['base_seed'], 123)
        self.assertEqual([x['name'] for x in batch['active_loras']], [u.BFS_HEAD_LORA_FILE, u.EXPOSURE_LORA_FILE, u.ANIVIVE_LORA_FILE])
        self.assertIn('Transform the image with balanced neutral exposure', batch['final_prompt'])
        self.assertIn('Transform the image to a realistic photo', batch['final_prompt'])

    def test_huggingface_blob_url_is_rewritten(self):
        u = self.utils
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(u, 'verify_safetensors_file', side_effect=[(False, 0, 'missing'), (True, 2, 'ok'), (True, 2, 'ok')]), \
             mock.patch.object(u.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0)) as run:
            u.download_lora_multisource('https://huggingface.co/user/model/blob/main/a.safetensors', tmp, 'a.safetensors')
            self.assertEqual(run.call_args.args[0][-1], 'https://huggingface.co/user/model/resolve/main/a.safetensors')

    def test_history_errors_and_empty_results_are_not_success(self):
        u = self.utils
        for history in ({'status': {'status_str': 'error', 'messages': ['failed']}}, {'outputs': {}}):
            response = mock.Mock(); response.read.return_value = json.dumps({'pid': history}).encode()
            with mock.patch.object(u.urllib.request, 'urlopen', return_value=response):
                with self.assertRaises(RuntimeError):
                    u._fetch_history_outputs('pid')

    def test_no_silent_old_images_on_empty_edit_input(self):
        u = self.utils
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(u, 'get_engine_dir', return_value=tmp):
            os.makedirs(os.path.join(tmp, 'input', 'batch_edit_images'))
            Image.new('RGB', (32, 64)).save(os.path.join(tmp, 'input', 'batch_edit_images', 'old.png'))
            with self.assertRaises(ValueError):
                u.load_multiple_raw_images('paths_or_urls', '', 'batch_edit_images', reuse_cached=False)

    def test_load_folder_and_zip_in_stable_order(self):
        u = self.utils
        import io
        import zipfile
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(u, 'get_engine_dir', return_value=tmp):
            folder = Path(tmp) / 'images'
            folder.mkdir()
            for name in ('b.png', 'a.png'):
                Image.new('RGB', (20, 30)).save(folder / name)
            items = u.load_multiple_raw_images('paths_or_urls', str(folder), reuse_cached=False)
            self.assertEqual([name for name, _ in items], ['a.png', 'b.png'])
            buf = io.BytesIO()
            Image.new('RGB', (15, 25)).save(buf, format='PNG')
            archive_path = Path(tmp) / 'images.zip'
            with zipfile.ZipFile(archive_path, 'w') as archive:
                archive.writestr('nested/one.png', buf.getvalue())
                archive.writestr('nested/broken.png', b'not an image')
            items = u.load_multiple_raw_images('paths_or_urls', str(archive_path), reuse_cached=False)
            self.assertEqual([name for name, _ in items], ['one.png'])

    def test_turbo_workflow_keeps_edit_image_and_seed(self):
        u = self.utils
        workflow = {
            'unet_loader': {'inputs': {}, 'class_type': 'UNETLoader'},
            'qwen_cache': {'inputs': {'model': ['unet_loader', 0]}, 'class_type': 'QwenImage21Cache'},
            'text_encode_edit': {'inputs': {'images.image_1': ['load_input_image', 0], 'negative_prompt': 'bad'}, 'class_type': 'TextEncodeQwenImage21'},
            'ksampler': {'inputs': {'seed': 321, 'steps': 20, 'positive': ['text_encode_edit', 0], 'latent_image': ['empty_latent', 0], 'model': ['qwen_cache', 0]}, 'class_type': 'KSampler'},
        }
        loras = [{'name': u.LIGHTNING_LORA_FILE, 'strength_model': 1, 'strength_clip': 1}]
        model, clip = u.build_lora_chain(workflow, loras, ['unet_loader', 0], ['clip_loader', 0], check_disk=False)
        workflow['qwen_cache']['inputs']['model'] = model
        u.apply_acceleration_to_workflow(workflow, loras, steps=4, cfg=1, sampler_name='euler')
        self.assertEqual(workflow['random_noise']['inputs']['noise_seed'], 321)
        self.assertEqual(workflow['text_encode_edit']['inputs']['images.image_1'], ['load_input_image', 0])
        self.assertEqual(workflow['ksampler']['class_type'], 'SamplerCustomAdvanced')
        self.assertNotIn('qwen_cache', workflow)

    def test_removed_redundant_turbos_are_gone_from_registry_and_dropdowns(self):
        u = self.utils
        for removed in (u.LIGHTNING_LORA_FILE, u.LIGHTNING_V2_RL_LORA_FILE, u.OFFICIAL_TURBO_8STEP_LORA_FILE,
                        u.VIGGLE_TURBO_UNET_FILE, u.VIGGLE_TURBO_LORA_R128, u.VIGGLE_TURBO_LORA_R256,
                        'civit_anything2real_google_drive.safetensors'):
            self.assertNotIn(removed, u.PRESET_LORA_REGISTRY)
        c2 = next(source(c) for c in self.nb['cells'] if source(c).startswith('# @title 2.'))
        for removed_flag in ('download_viggle_turbo_6step', 'download_lightning_4step',
                             'download_official_turbo_8step', 'download_civit_anything2real'):
            self.assertNotIn(removed_flag, c2)
        for cell in [c for c in self.nb['cells'] if source(c).startswith(('# @title 5.', '# @title 6.', '# @title 6B.'))]:
            src = source(cell)
            for slot in ('primary', 'secondary', 'tertiary', 'quaternary'):
                row = next(line for line in src.splitlines() if line.startswith(slot + '_lora = '))
                for bad in ('Lightning v1 Legacy', 'Lightning v2-RL', 'Official Qwen-Image-2.1 (8-Step)',
                            'Anything2Real (Google Drive)', 'Viggle'):
                    self.assertNotIn(bad, row)

    def test_omni_v02_lora_and_kohya_key_normalization(self):
        import struct
        u = self.utils
        reg = u.PRESET_LORA_REGISTRY[u.OMNI_V02_LORA_FILE]
        self.assertEqual(
            reg['url'],
            'https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1/resolve/main/omni_v0.2/chatrlabs-omni-lora-v0.2-bf16.safetensors',
        )
        self.assertEqual(reg['default_strength'], 1.0)
        self.assertTrue(reg['model_only'])
        self.assertEqual(u.resolve_lora_selection('Omni v0.2 (Uncensored) [NSFW]'), u.OMNI_V02_LORA_FILE)
        self.assertEqual(u.resolve_lora_selection('Omni v0.2 (Uncensored)'), u.OMNI_V02_LORA_FILE)
        self.assertIn('NSFW', reg.get('tags', []))

        # Omni v0.2 stacks cleanly with Turbo + BFS Head Swap via LoraLoaderModelOnly
        active = u.collect_active_loras([
            ('BFS Head Swap V1.1', '', -1),
            ('Omni v0.2 (Uncensored) [NSFW]', '', -1),
            ('Turbo: PrunaAI v0.2 (6-Step)', '', -1),
        ])
        wf = {}
        m, c = u.build_lora_chain(wf, active, ['unet', 0], ['clip', 0], check_disk=False)
        self.assertEqual(c, ['clip', 0])
        self.assertEqual([wf[f'lora_loader_{i}']['class_type'] for i in (1, 2, 3)], ['LoraLoaderModelOnly'] * 3)
        self.assertEqual(wf['lora_loader_2']['inputs']['lora_name'], u.OMNI_V02_LORA_FILE)
        warnings = u.check_lora_compatibility_warnings(u.collect_active_loras([('Omni v0.2 (Uncensored) [NSFW]', '', -1)]), cfg=1.0)
        self.assertTrue(any('Omni v0.2' in w for w in warnings))

        # Test bit-exact, idempotent Kohya -> ComfyUI Qwen-Image-2.1 key conversion
        raw_hdr = {
            '__metadata__': {'ss_network_dim': '128'},
            'lora_unet_transformer_blocks_0_attn_to_q.lora_down.weight': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]},
            'lora_unet_transformer_blocks_0_attn_to_out_0.alpha': {'dtype': 'F32', 'shape': [1], 'data_offsets': [4, 8]},
            'lora_unet_transformer_blocks_31_img_mlp_gate_layer.lora_up.weight': {'dtype': 'F32', 'shape': [1], 'data_offsets': [8, 12]},
            'lora_unet_transformer_blocks_31_img_mlp_proj.lora_down.weight': {'dtype': 'F32', 'shape': [1], 'data_offsets': [12, 16]},
            'lora_unet_transformer_blocks_31_img_mlp_out.lora_up.weight': {'dtype': 'F32', 'shape': [1], 'data_offsets': [16, 20]},
        }
        payload = b'AAAABBBBCCCCDDDDEEEE'
        hdr_bytes = json.dumps(raw_hdr).encode('utf-8')
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / u.OMNI_V02_LORA_FILE
            p.write_bytes(struct.pack('<Q', len(hdr_bytes)) + hdr_bytes + payload)
            self.assertTrue(u.normalize_kohya_qwen21_lora_keys(str(p)))
            # Second call is a no-op (idempotent)
            self.assertFalse(u.normalize_kohya_qwen21_lora_keys(str(p)))
            self.assertTrue(u.verify_safetensors_file(str(p), 0.0)[0])
            raw = p.read_bytes()
            new_hlen = struct.unpack('<Q', raw[:8])[0]
            self.assertEqual(new_hlen % 8, 0)
            new_hdr = json.loads(raw[8:8 + new_hlen].decode('utf-8'))
            self.assertEqual(raw[8 + new_hlen:], payload)
            for expected_key in (
                'transformer_blocks.0.attn.to_q.lora_down.weight',
                'transformer_blocks.0.attn.to_out.0.alpha',
                'transformer_blocks.31.img_mlp.gate_layer.lora_up.weight',
                'transformer_blocks.31.img_mlp.proj.lora_down.weight',
                'transformer_blocks.31.img_mlp.out.lora_up.weight',
            ):
                self.assertIn(expected_key, new_hdr)
            self.assertEqual(new_hdr['__metadata__'], {'ss_network_dim': '128'})

        # Present in Cell 2 (opt-in) and all 4 dropdowns in Cells 5, 6, 6B
        c2 = next(source(c) for c in self.nb['cells'] if source(c).startswith('# @title 2.'))
        self.assertIn('download_omni_v02 = False', c2)
        self.assertIn('OMNI_V02_LORA_FILE', c2)
        for cell in [c for c in self.nb['cells'] if source(c).startswith(('# @title 5.', '# @title 6.', '# @title 6B.'))]:
            src = source(cell)
            for slot in ('primary', 'secondary', 'tertiary', 'quaternary'):
                row = next(line for line in src.splitlines() if line.startswith(slot + '_lora = '))
                self.assertIn('Omni v0.2 (Uncensored) [NSFW]', row)

    def test_nsfw_realism_transform_and_anime2real_sunburst(self):
        u = self.utils
        rt_reg = u.PRESET_LORA_REGISTRY[u.REALISM_TRANSFORM_LORA_FILE]
        sb_reg = u.PRESET_LORA_REGISTRY[u.ANIME2REAL_SUNBURST_LORA_FILE]
        self.assertIn('NSFW', rt_reg['tags'])
        self.assertIn('NSFW', sb_reg['tags'])
        self.assertEqual(rt_reg['url'], 'https://drive.google.com/file/d/1xqZIGblPDDWsYOAa6Onw6JxwWHRqk6kY/view?usp=sharing')
        self.assertEqual(sb_reg['url'], 'https://drive.google.com/file/d/1-mFtsAM6b8yd97XsN4-MrpbkhG_izHgc/view?usp=sharing')
        self.assertEqual(rt_reg['source_page'], 'https://civitai.red/models/2985682/realism-transform?modelVersionId=3384983')
        self.assertEqual(sb_reg['source_page'], 'https://civitai.red/models/2959676/anime2real-gpt-image-25-sunburst-edition?modelVersionId=3457198')

        self.assertEqual(u.resolve_lora_selection('Realism Transform [NSFW]'), u.REALISM_TRANSFORM_LORA_FILE)
        self.assertEqual(u.resolve_lora_selection('Anime2Real Sunburst v2.5 [NSFW]'), u.ANIME2REAL_SUNBURST_LORA_FILE)
        self.assertEqual(u.resolve_lora_selection('Anime2Real (gpt-image 2.5-sunburst edition)'), u.ANIME2REAL_SUNBURST_LORA_FILE)

        rt = u.collect_active_loras([('Realism Transform [NSFW]', '', -1)])
        sb = u.collect_active_loras([('Anime2Real Sunburst v2.5 [NSFW]', '', -1)])
        self.assertEqual(rt[0]['strength_model'], 1.0)
        self.assertEqual(sb[0]['strength_model'], 1.0)

        self.assertEqual(u.add_lora_triggers('', rt), 'transform into realistic style.')
        self.assertEqual(u.add_lora_triggers(u.DEFAULT_EDIT_PROMPT, rt), 'transform into realistic style.')
        self.assertEqual(u.add_lora_triggers('transform into realistic style.', rt).lower().count('transform into realistic style.'), 1)
        self.assertIn('transform into realistic style.', u.add_lora_triggers('red dress', rt))

        self.assertEqual(u.add_lora_triggers('', sb), u.ANIME2REAL_SUNBURST_TRIGGER)
        self.assertEqual(u.add_lora_triggers(u.DEFAULT_EDIT_PROMPT, sb), u.ANIME2REAL_SUNBURST_TRIGGER)
        self.assertEqual(u.add_lora_triggers(u.ANIME2REAL_SUNBURST_TRIGGER, sb).lower().count('curvy and fit body'), 1)

        # Verify Google Drive gdown download routing works cleanly for both new presets
        gdown = types.ModuleType('gdown')
        gdown.download = mock.Mock(return_value='/tmp/ok')
        for reg, fname in [(rt_reg, u.REALISM_TRANSFORM_LORA_FILE), (sb_reg, u.ANIME2REAL_SUNBURST_LORA_FILE)]:
            with tempfile.TemporaryDirectory() as tmp, \
                 mock.patch.dict(sys.modules, {'gdown': gdown}), \
                 mock.patch.object(u, 'verify_safetensors_file', side_effect=[(False, 0, 'missing'), (True, 150.0, 'ok')]):
                plat, sz = u.download_lora_multisource(reg['url'], tmp, fname)
                self.assertEqual(plat, 'Google Drive')
                self.assertEqual(sz, 150.0)
                gdown.download.assert_called_with(reg['url'], os.path.join(tmp, fname), fuzzy=True, quiet=False)

        c2 = next(source(c) for c in self.nb['cells'] if source(c).startswith('# @title 2.'))
        self.assertIn('download_realism_transform = False', c2)
        self.assertIn('download_anime2real_sunburst = False', c2)
        for cell in [c for c in self.nb['cells'] if source(c).startswith(('# @title 5.', '# @title 6.', '# @title 6B.'))]:
            src = source(cell)
            for slot in ('primary', 'secondary', 'tertiary', 'quaternary'):
                row = next(line for line in src.splitlines() if line.startswith(slot + '_lora = '))
                options = json.loads(row.split('# @param ', 1)[1])
                self.assertIn('Realism Transform [NSFW]', options)
                self.assertIn('Anime2Real Sunburst v2.5 [NSFW]', options)
                self.assertIn('Omni v0.2 (Uncensored) [NSFW]', options)

    def test_preview_cap_and_cell6b_defaults_in_sync(self):
        u = self.utils
        import re
        # Verify display_comparison_preview caps > 12 cards cleanly
        rendered = []
        with mock.patch.object(u, 'display', side_effect=lambda x: rendered.append(getattr(x, 'data', x))):
            imgs = {f'img_{i}': Image.new('RGB', (16, 16)) for i in range(15)}
            u.display_comparison_preview('Many', imgs)
        self.assertIn('+3 more image(s)', rendered[0])

        # Verify Cell 6B _defaults_6b matches Cell 6B form defaults verbatim and all 12 dropdowns are identical
        c6b = next(source(c) for c in self.nb['cells'] if source(c).startswith('# @title 6B.'))
        m = re.search(r'_defaults_6b = (\{.*?\n    \})', c6b, re.S)
        defaults_6b = ast.literal_eval(m.group(1))
        for node in ast.parse(c6b).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in defaults_6b:
                    self.assertEqual(ast.literal_eval(node.value), defaults_6b[node.targets[0].id], node.targets[0].id)
        dropdowns = set()
        for cell in [c for c in self.nb['cells'] if source(c).startswith(('# @title 5.', '# @title 6.', '# @title 6B.'))]:
            src = source(cell)
            for slot in ('primary', 'secondary', 'tertiary', 'quaternary'):
                row = next(line for line in src.splitlines() if line.startswith(slot + '_lora = '))
                opts = tuple(json.loads(row.split('# @param ', 1)[1]))
                dropdowns.add(opts)
                default_val = ast.literal_eval(row.split(' = ', 1)[1].split(' # @param')[0])
                self.assertIn(default_val, opts)
        self.assertEqual(len(dropdowns), 1)

    def test_sequential_batch_head_workflow_uses_four_loras(self):
        u = self.utils
        img = Image.new('RGB', (100, 120))
        loras = u.collect_active_loras([(name, '', 1) for name in (
            u.BFS_HEAD_LORA_FILE, u.RESTORE_LORA_FILE, u.EXPOSURE_LORA_FILE, u.CONSISTENCY_LORA_FILE)])
        u.ensure_server_alive = lambda: None
        u.purge_backend_memory = lambda **kwargs: None
        u.ensure_loras_downloaded = lambda active: None
        u.get_vram_stats = lambda: {'vram_total_gb': 16, 'vram_free_gb': 12, 'device_name': 'mock'}
        u.display = lambda *args, **kwargs: None
        u.save_processed_image = lambda image, name, **kwargs: (name, 100, 120)
        seen = []
        def generate(wf, *args, **kwargs):
            seen.append(copy.deepcopy(wf))
            return [img]
        generate.last_saved_paths = []
        u.execute_comfy_generation = generate
        with mock.patch.object(u.random, 'sample', return_value=[101, 202]):
            output = u.execute_batch_head_swap_6b(
            target_items=[('one', img), ('two', img)], raw_pic2=img,
            final_prompt=u.add_lora_triggers('head_swap:', loras), negative_prompt='',
            dimension_mode='Match Target Image (Picture 1)', scene_megapixels=1,
            lower_dimensions_for_speed=False, speed_target_resolution='', aspect_ratio='1:1 (Square)',
            custom_width=1024, custom_height=1024, steps=20, base_seed=-1, cfg=1,
            sampler_name='euler', scheduler='simple', active_loras=loras, parallel_2_images=False,
                show_side_by_side_comparison=False, create_zip_bundle=False)
        self.assertEqual(len(output), 2)
        self.assertEqual([wf['ksampler']['inputs']['seed'] for wf in seen], [101, 202])
        for workflow in seen:
            self.assertIn('lora_loader_4', workflow)
            self.assertIn('Transform the image with balanced neutral exposure', workflow['text_encode_head']['inputs']['prompt'])
            self.assertIn('images.image_2', workflow['text_encode_head']['inputs'])

    def test_parallel_head_recovery_keeps_already_completed_output(self):
        u = self.utils
        img = Image.new('RGB', (100, 120))
        u.ensure_server_alive = lambda: None
        u.purge_backend_memory = lambda **kwargs: None
        u.get_vram_stats = lambda: {'vram_total_gb': 16, 'vram_free_gb': 12, 'device_name': 'mock'}
        u.display = lambda *args, **kwargs: None
        u.render_dashboard = lambda *args, **kwargs: None
        u.save_processed_image = lambda image, name, **kwargs: (name, 100, 120)
        ids = iter(['first', 'second'])
        u.queue_prompt = lambda wf: {'prompt_id': next(ids)}
        u._fetch_history_outputs = lambda pid: [img]
        saved = []
        u._save_and_display_result = lambda imgs, *args, **kwargs: saved.append('recovered') or ['recovered.png']
        generated = []
        def generate(wf, *args, **kwargs):
            generated.append(wf)
            return [img]
        generate.last_saved_paths = ['retry.png']
        u.execute_comfy_generation = generate
        class WS:
            def __init__(self):
                self.messages = iter([
                    json.dumps({'type': 'executing', 'data': {'prompt_id': 'first', 'node': None}}),
                    json.dumps({'type': 'execution_error', 'data': {'prompt_id': 'second', 'exception_message': 'failure'}}),
                ])
            def connect(self, *args, **kwargs): pass
            def settimeout(self, *args, **kwargs): pass
            def close(self): pass
            def recv(self): return next(self.messages)
        with mock.patch.object(u.websocket, 'WebSocket', WS):
            output = u.execute_batch_head_swap_6b(
                target_items=[('one', img), ('two', img)], raw_pic2=img, final_prompt='head_swap:', negative_prompt='',
                dimension_mode='Match Target Image (Picture 1)', scene_megapixels=1, lower_dimensions_for_speed=False,
                speed_target_resolution='', aspect_ratio='1:1 (Square)', custom_width=1024, custom_height=1024,
                steps=20, base_seed=123, cfg=1, sampler_name='euler', scheduler='simple', active_loras=[],
                parallel_2_images=True, show_side_by_side_comparison=False, create_zip_bundle=False)
        self.assertEqual(len(output), 2)
        self.assertEqual(saved, ['recovered'])
        self.assertEqual(len(generated), 1)

    def test_edit_random_seeds_are_unique_and_reach_turbo_workflows(self):
        import random
        u = self.utils
        cell = next(source(c) for c in self.nb['cells'] if source(c).startswith('# @title 5.'))
        cell = cell.replace('secondary_lora = "None" # @param', f'secondary_lora = "{u.LIGHTNING_LORA_FILE}" # @param')
        img = Image.new('RGB', (100, 120))
        u.load_multiple_raw_images = lambda **kwargs: [(f'{i}.png', img) for i in range(3)]
        u.save_processed_image = lambda image, name, **kwargs: (name, 100, 120)
        u.ensure_loras_downloaded = lambda active: None
        u.purge_backend_memory = lambda **kwargs: None
        generated = []
        def generate(wf, title, w, h, seed, summary, **kwargs):
            generated.append((copy.deepcopy(wf), seed))
            return [img]
        generate.last_saved_paths = []
        u.execute_comfy_generation = generate
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(u, 'get_output_dir', return_value=tmp), \
             mock.patch.object(random, 'sample', return_value=[101, 202, 303]) as sample, \
             mock.patch.dict(sys.modules, {'qwen_studio_utils': u}):
            namespace = {}
            exec(compile(cell, 'random_batch', 'exec'), namespace)
        sample.assert_called_once()
        self.assertEqual([seed for _, seed in generated], [101, 202, 303])
        self.assertEqual(namespace['batch_seeds'], [101, 202, 303])
        for wf, item_seed in generated:
            self.assertEqual(wf['random_noise']['inputs']['noise_seed'], item_seed)
            self.assertEqual(wf['ksampler']['class_type'], 'SamplerCustomAdvanced')

    def test_edit_rejects_invalid_seed_before_loading_images(self):
        u = self.utils
        cell = next(source(c) for c in self.nb['cells'] if source(c).startswith('# @title 5.')).replace('seed = -1 # @param', 'seed = -2 # @param')
        u.load_multiple_raw_images = mock.Mock()
        with mock.patch.dict(sys.modules, {'qwen_studio_utils': u}):
            with self.assertRaisesRegex(ValueError, 'Seed must be'):
                exec(compile(cell, 'invalid_seed', 'exec'), {})
        u.load_multiple_raw_images.assert_not_called()

    def test_edit_batch_runs_each_graph_sequentially_and_zips_successes(self):
        u = self.utils
        cell = next(source(c) for c in self.nb['cells'] if source(c).startswith('# @title 5. Multi-Image'))
        cell = cell.replace('seed = -1 # @param', 'seed = 123 # @param')
        cell = cell.replace('secondary_lora = "None" # @param', f'secondary_lora = "{u.ANIVIVE_LORA_FILE}" # @param')
        cell = cell.replace('tertiary_lora = "None" # @param', f'tertiary_lora = "{u.RESTORE_LORA_FILE}" # @param')
        cell = cell.replace('quaternary_lora = "None" # @param', f'quaternary_lora = "{u.EXPOSURE_LORA_FILE}" # @param')
        items = [('landscape.png', Image.new('RGB', (400, 200))), ('portrait.png', Image.new('RGB', (200, 400))), ('bad.png', Image.new('RGB', (200, 200)))]
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            def generate(workflow, title, w, h, seed, summary, **kwargs):
                calls.append((copy.deepcopy(workflow), w, h, seed, kwargs))
                if len(calls) == 2:
                    raise RuntimeError('test failure')
                path = os.path.join(tmp, f'result{len(calls)}.png')
                Image.new('RGB', (w, h)).save(path)
                generate.last_saved_paths = [path]
                return [Image.new('RGB', (w, h))]
            generate.last_saved_paths = []
            u.load_multiple_raw_images = lambda **kwargs: items
            u.save_processed_image = lambda img, filename, target_dims: (f'input{img.width}x{img.height}.png', *target_dims)
            u.ensure_loras_downloaded = lambda loras: None
            u.execute_comfy_generation = generate
            u.purge_backend_memory = lambda **kwargs: None
            u.get_output_dir = lambda: tmp
            with mock.patch.dict(sys.modules, {'qwen_studio_utils': u}):
                namespace = {}
                exec(compile(cell, 'batch_edit', 'exec'), namespace)
            self.assertEqual(len(calls), 3)
            self.assertEqual([call[3] for call in calls], [123, 123, 123])
            self.assertEqual([call[0]['ksampler']['inputs']['seed'] for call in calls], [123, 123, 123])
            self.assertGreater(calls[0][1], calls[0][2])
            self.assertLess(calls[1][1], calls[1][2])
            self.assertTrue(all('images.image_2' not in call[0]['text_encode_edit']['inputs'] for call in calls))
            for wf, _, _, _, _ in calls:
                self.assertIn('lora_loader_4', wf)
                self.assertIn('Transform the image with balanced neutral exposure', wf['text_encode_edit']['inputs']['prompt'])
                self.assertIn('Transform the image to a realistic photo', wf['text_encode_edit']['inputs']['prompt'])
            self.assertEqual(len(namespace['batch_failures']), 1)
            import zipfile
            archives = list(Path(tmp).glob('*.zip'))
            self.assertEqual(len(archives), 1)
            with zipfile.ZipFile(archives[0]) as archive:
                self.assertEqual(sorted(archive.namelist()), ['result1.png', 'result3.png'])

    def test_removed_4step_not_in_registry_or_dropdowns(self):
        u = self.utils
        self.assertNotIn(u.LIGHTNING_V2_RL_LORA_FILE, u.PRESET_LORA_REGISTRY)
        self.assertNotIn('Turbo: LightX2V Lightning v2-RL (4-Step)', u.LORA_DROPDOWN_LABEL_TO_FILE)
        cell2 = next(source(c) for c in self.nb['cells'] if source(c).startswith('# @title 2.'))
        self.assertNotIn('LIGHTNING_V2_RL_LORA_FILE', cell2)

    def test_gpu_vae_precision_and_server_flags(self):
        u = self.utils
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('QWEN_VAE_PRECISION', None)
            with mock.patch.object(u, 'detect_gpu_info', return_value={'name': 'Tesla T4', 'major': 7, 'minor': 5, 'compute_cap': '7.5', 'vram_total_gb': 15.0}):
                self.assertEqual(u.get_recommended_vae_flags(u.OFFICIAL_VAE_FILE), ['--fp32-vae'])
                self.assertEqual(u.get_recommended_vae_flags(u.TEXTURE_FIX_VAE_FILE), ['--fp16-vae'])
            with mock.patch.object(u, 'detect_gpu_info', return_value={'name': 'NVIDIA L4', 'major': 8, 'minor': 9, 'compute_cap': '8.9', 'vram_total_gb': 22.5}):
                self.assertEqual(u.get_recommended_vae_flags(u.OFFICIAL_VAE_FILE), ['--bf16-vae'])
                self.assertEqual(u.get_recommended_vae_flags(u.TEXTURE_FIX_VAE_FILE), ['--bf16-vae'])
        with mock.patch.dict(os.environ, {'QWEN_VAE_PRECISION': 'fp16'}):
            self.assertEqual(u.get_recommended_vae_flags(), ['--fp16-vae'])

        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(u, 'get_engine_dir', return_value=tmp), \
             mock.patch.object(u, 'ensure_custom_nodes_installed'), \
             mock.patch.object(u, 'get_recommended_vae_flags', return_value=['--fp32-vae']), \
             mock.patch.object(u.subprocess, 'Popen') as popen:
            u.launch_inference_server()
            cmd = popen.call_args.args[0]
            self.assertIn('--fp32-vae', cmd)
            self.assertNotIn('--fp16-vae', cmd)
            self.assertNotIn('--fast', cmd)
            self.assertIn('--disable-partner-nodes', cmd)
            self.assertIn('--disable-auto-launch', cmd)
            self.assertIn('--disable-product-tips', cmd)
            if u._server_log_handle is not None:
                u._server_log_handle.close()

    def test_native_latent_and_int8_kv_cache_in_inference_cells(self):
        for cell in [c for c in self.nb['cells'] if source(c).startswith(('# @title 5.', '# @title 6.'))]:
            src = source(cell)
            self.assertNotIn('"class_type": "EmptyLatentImage"', src)
            self.assertIn('"dtype": "int8"', src)
            expected_link = '["text_encode_edit", 2]' if source(cell).startswith('# @title 5.') else '["text_encode_head", 2]'
            self.assertIn(f'"latent_image": {expected_link}', src)
        self.assertNotIn('"class_type": "EmptyLatentImage"', source(self.nb['cells'][1]))
        self.assertIn('"dtype": "int8"', source(self.nb['cells'][1]))

    def test_detail_enhancer_custom_prompt_and_compat_warnings(self):
        u = self.utils
        active = u.collect_active_loras([(u.DETAIL_ENHANCER_LORA_FILE, '', -1)])
        custom = u.add_lora_triggers('Sharpen the eyes and clothing carefully.', active, True)
        self.assertTrue(custom.endswith('enhance this image'))
        self.assertNotIn('Sharpen textures and surfaces', custom)
        combo = u.collect_active_loras([(u.RESTORE_LORA_FILE, '', -1), (u.CONSISTENCY_LORA_FILE, '', -1)])
        warnings = u.check_lora_compatibility_warnings(combo, negative_prompt='blurry', cfg=1.0)
        self.assertTrue(any('Restore + Consistency' in w for w in warnings))
        self.assertTrue(any('CFG=1.0' in w for w in warnings))
        custom_wf = {}
        custom_active = u.collect_active_loras([('Custom (Enter filename below)', 'unknown_user.safetensors', 0.9)])
        m, c = u.build_lora_chain(custom_wf, custom_active, ['unet', 0], ['clip', 0], check_disk=False)
        self.assertEqual(custom_wf['lora_loader_1']['class_type'], 'LoraLoader')
        self.assertEqual(c, ['lora_loader_1', 1])

    def test_oom_in_vaedecode_retries_tiled_at_full_resolution(self):
        u = self.utils
        img = Image.new('RGB', (128, 128))
        wf = {
            'load_input_image': {'inputs': {'image': 'x.png'}, 'class_type': 'LoadImage'},
            'text_encode_edit': {'inputs': {}, 'class_type': 'TextEncodeQwenImage21'},
            'ksampler': {'inputs': {'seed': 1, 'steps': 4, 'sampler_name': 'euler', 'scheduler': 'simple'}, 'class_type': 'KSampler'},
            'vae_decode': {'inputs': {'samples': ['ksampler', 0], 'vae': ['vae_loader', 0]}, 'class_type': 'VAEDecode'},
        }
        calls = {'n': 0}
        class WS:
            def connect(self, *a, **kw): pass
            def settimeout(self, *a, **kw): pass
            def close(self): pass
            def recv(self):
                calls['n'] += 1
                if calls['n'] == 1:
                    return json.dumps({'type': 'execution_error', 'data': {'prompt_id': 'p1', 'node_type': 'VAEDecode', 'exception_type': 'OutOfMemoryError', 'exception_message': 'Allocation on device'}})
                return json.dumps({'type': 'executing', 'data': {'prompt_id': 'p2', 'node': None}})
        fake_ws = types.SimpleNamespace(WebSocket=WS, WebSocketTimeoutException=TimeoutError)
        pids = iter([{'prompt_id': 'p1'}, {'prompt_id': 'p2'}])
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(u, 'websocket', fake_ws), \
             mock.patch.object(u, 'display', return_value=types.SimpleNamespace(update=lambda *a, **kw: None)), \
             mock.patch.object(u, 'ensure_server_alive'), \
             mock.patch.object(u, 'purge_backend_memory'), \
             mock.patch.object(u, 'queue_prompt', side_effect=lambda w: next(pids)), \
             mock.patch.object(u, '_fetch_history_outputs', return_value=[img]), \
             mock.patch.object(u, 'get_output_dir', return_value=tmp), \
             mock.patch.object(u.time, 'sleep'):
            out = u.execute_comfy_generation(wf, 'Test', 1024, 1024, 1, 'None')
        self.assertEqual(len(out), 1)
        self.assertEqual(wf['vae_decode']['class_type'], 'VAEDecodeTiled')
        # Output kept full 1024x1024 resolution!
        self.assertEqual(wf['load_input_image']['inputs']['image'], 'x.png')

    def test_atomic_stream_download_and_opaque_alpha_strip(self):
        u = self.utils
        class FakeResp:
            headers = {}
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def raise_for_status(self): pass
            def iter_content(self, chunk_size): yield b'abc'; yield b'def'
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'model.safetensors'
            with mock.patch.object(u.requests, 'get', return_value=FakeResp()):
                u.stream_download('https://example.com/m', str(target))
            self.assertEqual(target.read_bytes(), b'abcdef')
            self.assertFalse((Path(tmp) / 'model.safetensors.part').exists())

            class FailResp(FakeResp):
                def iter_content(self, chunk_size):
                    yield b'partial'
                    raise ConnectionError('dropped')
            target.write_bytes(b'good_existing')
            with mock.patch.object(u.requests, 'get', return_value=FailResp()):
                with self.assertRaises(ConnectionError):
                    u.stream_download('https://example.com/m', str(target))
            self.assertEqual(target.read_bytes(), b'good_existing')
            self.assertFalse((Path(tmp) / 'model.safetensors.part').exists())

            opaque = Image.new('RGBA', (16, 16), (10, 20, 30, 255))
            transp = Image.new('RGBA', (16, 16), (10, 20, 30, 128))
            with mock.patch.object(u, 'get_output_dir', return_value=tmp):
                p1 = u._save_and_display_result([opaque], 'op', 1, 0.1)[0]
                p2 = u._save_and_display_result([transp], 'tr', 2, 0.1)[0]
            with Image.open(p1) as im1, Image.open(p2) as im2:
                self.assertEqual(im1.mode, 'RGB')
                self.assertEqual(im2.mode, 'RGBA')

    def test_parallel_head_recovery_clears_queue_and_keeps_completed(self):
        u = self.utils
        img = Image.new('RGB', (100, 120))
        saved = []
        generated = []
        def generate(wf, *args, **kwargs):
            generated.append(wf)
            return [img]
        generate.last_saved_paths = ['retry.png']
        class WS:
            def __init__(self):
                self.messages = iter([
                    json.dumps({'type': 'executing', 'data': {'prompt_id': 'first', 'node': None}}),
                    json.dumps({'type': 'execution_error', 'data': {'prompt_id': 'second', 'node_type': 'KSampler', 'exception_type': 'RuntimeError', 'exception_message': 'boom'}}),
                ])
            def connect(self, *args, **kwargs): pass
            def settimeout(self, *args, **kwargs): pass
            def close(self): pass
            def recv(self): return next(self.messages)
        fake_ws = types.SimpleNamespace(WebSocket=WS, WebSocketTimeoutException=TimeoutError)
        ids = iter(['first', 'second'])
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(u, 'get_engine_dir', return_value=tmp), \
             mock.patch.object(u, 'websocket', fake_ws), \
             mock.patch.object(u, 'ensure_server_alive'), \
             mock.patch.object(u, 'interrupt_and_clear_queue') as clear_q, \
             mock.patch.object(u, 'purge_backend_memory') as purge, \
             mock.patch.object(u, 'get_vram_stats', return_value={'vram_total_gb': 16, 'vram_free_gb': 12, 'device_name': 'mock'}), \
             mock.patch.object(u, 'display'), \
             mock.patch.object(u, 'render_dashboard'), \
             mock.patch.object(u, 'queue_prompt', side_effect=lambda wf: {'prompt_id': next(ids)}), \
             mock.patch.object(u, '_fetch_history_outputs', return_value=[img]), \
             mock.patch.object(u, '_save_and_display_result', side_effect=lambda *a, **kw: saved.append('recovered') or ['recovered.png']), \
             mock.patch.object(u, 'execute_comfy_generation', generate):
            output = u.execute_batch_head_swap_6b(
                target_items=[('one', img), ('two', img)], raw_pic2=img, final_prompt='head_swap:', negative_prompt='',
                dimension_mode='Match Target Image (Picture 1)', scene_megapixels=1, lower_dimensions_for_speed=False,
                speed_target_resolution='', aspect_ratio='1:1 (Square)', custom_width=1024, custom_height=1024,
                steps=20, base_seed=123, cfg=1, sampler_name='euler', scheduler='simple', active_loras=[],
                parallel_2_images=True, show_side_by_side_comparison=False, create_zip_bundle=False)
        clear_q.assert_called_once()
        # Non-OOM recovery must NOT force-unload the 16 GB models
        self.assertIn(mock.call(unload_models=False), purge.call_args_list)
        self.assertNotIn(mock.call(unload_models=True), purge.call_args_list)
        self.assertEqual(len(output), 2)
        self.assertEqual(saved, ['recovered'])
        self.assertEqual(len(generated), 1)
        # Transient pic1 PNGs cleaned up while head_pic2_ref.png stays protected
        self.assertEqual(list((Path(tmp) / 'input').glob('head_batch_pic1_*.png')), [])

    def test_cell2_continues_when_one_lora_download_fails(self):
        u = self.utils
        cell2 = next(source(c) for c in self.nb['cells'] if source(c).startswith('# @title 2.'))
        calls = []
        def fake_dl(url, output_dir, exact_filename, **kwargs):
            calls.append(exact_filename)
            if exact_filename == u.BFS_HEAD_LORA_FILE:
                raise RuntimeError('quota exceeded')
            return 'Hugging Face', 100.0
        u.download_lora_multisource = fake_dl
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(u, 'get_models_dir', return_value=tmp), \
             mock.patch.dict(sys.modules, {'qwen_studio_utils': u}):
            ns = {}
            exec(compile(cell2, 'cell2', 'exec'), ns)
        self.assertIn(u.BFS_HEAD_LORA_FILE, calls)
        self.assertIn(u.PRUNA_V02_6STEP_LORA_FILE, calls)
        self.assertIn('FAILED', ns['results_rows'])
        self.assertIn('DOWNLOADED', ns['results_rows'])

    def test_cleanup_protects_refs_and_html_is_escaped(self):
        u = self.utils
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(u, 'get_engine_dir', return_value=tmp):
            inp = Path(tmp) / 'input'
            inp.mkdir()
            (inp / 'edit_input_image_123456.png').write_bytes(b'x')
            (inp / 'head_pic2_ref.png').write_bytes(b'keep')
            (inp / 'cell6_last_settings.json').write_bytes(b'{}')
            u.cleanup_temp_inputs(['edit_input_image_123456.png', 'head_pic2_ref.png', 'cell6_last_settings.json'])
            self.assertFalse((inp / 'edit_input_image_123456.png').exists())
            self.assertTrue((inp / 'head_pic2_ref.png').exists())
            self.assertTrue((inp / 'cell6_last_settings.json').exists())

        rendered = []
        fake_handle = types.SimpleNamespace(update=lambda x: rendered.append(x))
        u.render_dashboard(fake_handle, '<script>alert(1)</script>', 's<b>', 'n<i>', 50, 1.0, 1, '1x1', 'None')
        html_out = getattr(rendered[0], 'data', rendered[0])
        self.assertNotIn('<script>', html_out)
        self.assertIn('&lt;SCRIPT&gt;', html_out)

    def test_qwen_turbo_nodes_dedups_viggle_when_viggle_file_exists(self):
        u = self.utils
        fake_torch = types.ModuleType('torch')
        fake_torch.float32 = 'float32'
        fake_torch.Tensor = list
        fake_torch.tensor = lambda data, **kwargs: list(data)
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(u, 'get_engine_dir', return_value=tmp), \
             mock.patch.object(u.urllib.request, 'urlopen', side_effect=OSError('offline')), \
             mock.patch.dict(sys.modules, {'torch': fake_torch}):
            cdir = Path(tmp) / 'custom_nodes'
            cdir.mkdir(parents=True)
            (cdir / 'viggle_turbo.py').write_text('NODE_CLASS_MAPPINGS = {}', encoding='utf-8')
            u.ensure_custom_nodes_installed()
            node_file = cdir / 'qwen_turbo_nodes.py'
            mod = types.ModuleType('qwen_turbo_nodes')
            mod.__file__ = str(node_file)
            exec(compile(node_file.read_text(encoding='utf-8'), str(node_file), 'exec'), mod.__dict__)
            self.assertIn('QwenTurboSigmas', mod.NODE_CLASS_MAPPINGS)
            self.assertNotIn('ViggleTurboSigmas', mod.NODE_CLASS_MAPPINGS)

    def test_cell6b_rejects_invalid_seed_before_loading_images(self):
        u = self.utils
        cell6b = next(source(c) for c in self.nb['cells'] if source(c).startswith('# @title 6B.')).replace('seed = -1 # @param', 'seed = -2 # @param')
        u.load_or_reuse_reference_image = mock.Mock()
        u.load_multiple_raw_images = mock.Mock()
        u.load_cell6_config = lambda: {}
        with mock.patch.dict(sys.modules, {'qwen_studio_utils': u}):
            with self.assertRaisesRegex(ValueError, 'Seed must be'):
                exec(compile(cell6b, 'cell6b_bad_seed', 'exec'), {})
        u.load_or_reuse_reference_image.assert_not_called()
        u.load_multiple_raw_images.assert_not_called()

    def test_studio_model_config_texture_fix_vae_and_w4a8_te(self):
        u = self.utils
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(u, 'get_engine_dir', return_value=tmp):
            # Defaults when no config and no files on disk
            self.assertEqual(u.get_active_vae_filename(), u.TEXTURE_FIX_VAE_FILE)
            self.assertEqual(u.get_active_text_encoder_filename(), u.W4A8_TEXT_ENCODER_FILE)
            # Falls back to official/INT8 if only those exist on disk
            vae_dir = Path(tmp) / 'models' / 'vae'
            te_dir = Path(tmp) / 'models' / 'text_encoders'
            vae_dir.mkdir(parents=True)
            te_dir.mkdir(parents=True)
            (vae_dir / u.OFFICIAL_VAE_FILE).write_bytes(b'x')
            (te_dir / u.INT8_TEXT_ENCODER_FILE).write_bytes(b'x')
            self.assertEqual(u.get_active_vae_filename(), u.OFFICIAL_VAE_FILE)
            self.assertEqual(u.get_active_text_encoder_filename(), u.INT8_TEXT_ENCODER_FILE)
            # Explicit saved config takes precedence and survives cleanup_temp_inputs
            u.save_studio_model_config(u.TEXTURE_FIX_VAE_FILE, u.W4A8_TEXT_ENCODER_FILE)
            u.cleanup_temp_inputs(['studio_model_config.json'])
            self.assertEqual(u.get_active_vae_filename(), u.TEXTURE_FIX_VAE_FILE)
            self.assertEqual(u.get_active_text_encoder_filename(), u.W4A8_TEXT_ENCODER_FILE)
        c1 = source(self.nb['cells'][1])
        self.assertIn('use_texture_fix_vae = True', c1)
        self.assertIn('use_w4a8_text_encoder = True', c1)
        self.assertIn('madebyollin/texture-fix-vae-for-qwen-image-2.1', c1)
        for idx in (4, 5):
            src = source(self.nb['cells'][idx])
            self.assertIn('"clip_name": get_active_text_encoder_filename()', src)
            self.assertIn('"vae_name": get_active_vae_filename()', src)

    def test_pruna_v02_and_official_turbo_8step_presets(self):
        u = self.utils
        # 1. PrunaAI v0.2 (6-step, dynamic shifting, KV cache ON)
        p_reg = u.PRESET_LORA_REGISTRY[u.PRUNA_V02_6STEP_LORA_FILE]
        self.assertEqual(
            p_reg['url'],
            'https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/loras/p_q_image_2.1_6_steps_v0.2_comfyui_bf16.safetensors',
        )
        p_active = u.collect_active_loras([(u.PRUNA_V02_6STEP_LORA_FILE, '', -1)])
        self.assertEqual(p_active[0]['strength_model'], 1.0)
        steps, cfg, sampler, accel = u.optimize_sampling_for_active_loras(p_active, 20, 2.5, 'heun', auto_optimize=False)
        self.assertEqual((steps, cfg, sampler), (6, 1.0, 'euler'))
        self.assertEqual(accel['mode'], 'pruna_6step_v02')
        self.assertTrue(accel['use_dynamic_shifting'])
        self.assertFalse(accel['bypass_kv_cache'])
        wf = {
            'unet_loader': {'inputs': {}, 'class_type': 'UNETLoader'},
            'qwen_cache': {'inputs': {'device': 'auto', 'dtype': 'int8', 'model': ['unet_loader', 0]}, 'class_type': 'QwenImage21Cache'},
            'text_encode_edit': {'inputs': {'images.image_1': ['load_input_image', 0], 'negative_prompt': 'bad'}, 'class_type': 'TextEncodeQwenImage21'},
            'ksampler': {'inputs': {'seed': 11, 'steps': 6, 'positive': ['text_encode_edit', 0], 'latent_image': ['text_encode_edit', 2], 'model': ['qwen_cache', 0]}, 'class_type': 'KSampler'},
        }
        m, c = u.build_lora_chain(wf, p_active, ['unet_loader', 0], ['clip_loader', 0], check_disk=False)
        wf['qwen_cache']['inputs']['model'] = m
        self.assertEqual(c, ['clip_loader', 0])
        self.assertEqual(wf['lora_loader_1']['class_type'], 'LoraLoaderModelOnly')
        u.apply_acceleration_to_workflow(wf, p_active, steps=steps, cfg=cfg, sampler_name=sampler)
        self.assertIn('qwen_cache', wf)
        self.assertEqual(wf['turbo_sigmas']['inputs']['nodes'], '1.0, 0.925, 0.85, 0.625, 0.375, 0.125')
        self.assertEqual((wf['turbo_sigmas']['inputs']['base_shift'], wf['turbo_sigmas']['inputs']['max_shift']), (0.5, 0.9))
        self.assertEqual(u.format_active_loras_badge(p_active), '1 Active (⚡ Pruna v0.2 6-Step)')

        # Verify 1024x1024 (64x64 latent = 4096 tokens) dynamic shift matches Pruna's comfyui_manual_sigmas!
        fake_torch = types.ModuleType('torch')
        fake_torch.float32 = 'float32'
        fake_torch.Tensor = list
        fake_torch.tensor = lambda data, **kwargs: list(data)
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(u, 'get_engine_dir', return_value=tmp), \
             mock.patch.object(u.urllib.request, 'urlopen', side_effect=OSError('offline')), \
             mock.patch.dict(sys.modules, {'torch': fake_torch}):
            u.ensure_custom_nodes_installed()
            node_file = Path(tmp) / 'custom_nodes' / 'qwen_turbo_nodes.py'
            mod = types.ModuleType('qwen_turbo_nodes')
            exec(compile(node_file.read_text(encoding='utf-8'), str(node_file), 'exec'), mod.__dict__)
            class FakeLatent:
                shape = (1, 64, 64, 64)
            sigmas, = mod.QwenTurboSigmas().get_sigmas({'samples': FakeLatent()}, nodes=u.PRUNA_V02_6STEP_NODES, base_shift=0.5, max_shift=0.9)
            expected = [1.0, 0.961054, 0.918949, 0.769302, 0.545554, 0.222292, 0.0]
            for got, exp in zip(sigmas, expected):
                self.assertAlmostEqual(got, exp, places=4)

        # 2. Mutual exclusion across remaining acceleration adapters
        for pair in [
            (u.PRUNA_V02_6STEP_LORA_FILE, u.DMD2_2STEP_LORA_FILE),
            (u.PRUNA_V02_6STEP_LORA_FILE, u.VIGGLE_TURBO_UNET_FILE),
            (u.DMD2_2STEP_LORA_FILE, u.VIGGLE_TURBO_UNET_FILE),
        ]:
            with self.assertRaisesRegex(ValueError, 'multiple acceleration'):
                u.collect_active_loras([(pair[0], '', 1), (pair[1], '', 1)])

        # 3. Cell 2 defaults & all 4 dropdowns in Cells 5, 6, 6B
        c2 = next(source(c) for c in self.nb['cells'] if source(c).startswith('# @title 2.'))
        self.assertIn('download_pruna_6step_v02 = True', c2)
        self.assertIn('download_dmd2_2step = True', c2)
        self.assertIn('download_anivive = False', c2)
        self.assertIn('download_civit_manga2real = False', c2)
        self.assertIn('download_civit_morereal = False', c2)
        self.assertNotIn('download_official_turbo_8step', c2)
        self.assertNotIn('download_lightning_4step', c2)
        self.assertNotIn('download_civit_anything2real', c2)
        self.assertNotIn('download_viggle_turbo_6step', c2)
        for cell in [c for c in self.nb['cells'] if source(c).startswith(('# @title 5.', '# @title 6.', '# @title 6B.'))]:
            src = source(cell)
            for slot in ('primary', 'secondary', 'tertiary', 'quaternary'):
                row = next(line for line in src.splitlines() if line.startswith(slot + '_lora = '))
                options = json.loads(row.split('# @param ', 1)[1])
                resolved = {u.resolve_lora_selection(opt) for opt in options if opt not in ('None', 'Custom (Enter filename below)')}
                self.assertIn(u.PRUNA_V02_6STEP_LORA_FILE, resolved)
                self.assertIn('Turbo: PrunaAI v0.2 (6-Step)', options)
                self.assertNotIn('Turbo: Official Qwen-Image-2.1 (8-Step)', options)
                self.assertNotIn('Turbo: LightX2V Lightning v2-RL (4-Step)', options)
                self.assertNotIn('Anything2Real (Google Drive)', options)

    def test_sarvam_tez_2step_preset_and_shift_terminal(self):
        import io
        from contextlib import redirect_stdout
        u = self.utils
        reg = u.PRESET_LORA_REGISTRY[u.SARVAM_TEZ_2STEP_LORA_FILE]
        self.assertEqual(
            reg['url'],
            'https://huggingface.co/sarvamaigc/Qwen-Image-2.1-Sarvam-Tez/resolve/main/Qwen-Image-2.1-sarvam-tez-2step-lora-r256.safetensors',
        )
        self.assertTrue(reg['model_only'])
        self.assertFalse(reg['use_kv_cache'])
        self.assertEqual(reg['shift_terminal'], 0.02)
        self.assertEqual(u.resolve_lora_selection('Turbo: Sarvam-Tez v1.1 (2-Step · T2I)'), u.SARVAM_TEZ_2STEP_LORA_FILE)

        active = u.collect_active_loras([('Turbo: Sarvam-Tez v1.1 (2-Step · T2I)', '', -1)])
        self.assertEqual(active[0]['strength_model'], 1.0)
        buf = io.StringIO()
        with redirect_stdout(buf):
            steps, cfg, sampler, accel = u.optimize_sampling_for_active_loras(active, 20, 2.5, 'er_sde', auto_optimize=True)
        self.assertEqual((steps, cfg, sampler), (2, 1.0, 'euler'))
        self.assertEqual(accel['mode'], 'sarvam_tez_2step')
        self.assertTrue(accel['bypass_kv_cache'])
        self.assertIn("overrides sampler 'er_sde' -> 'euler'", buf.getvalue())
        self.assertIn('overrides CFG 2.5 -> 1.0', buf.getvalue())
        self.assertEqual(u.format_active_loras_badge(active), '1 Active (⚡ Sarvam-Tez 2-Step)')
        self.assertTrue(any('text-to-image only' in w for w in u.check_lora_compatibility_warnings(active)))

        wf = {
            'unet_loader': {'inputs': {}, 'class_type': 'UNETLoader'},
            'qwen_cache': {'inputs': {'device': 'auto', 'dtype': 'int8', 'model': ['unet_loader', 0]}, 'class_type': 'QwenImage21Cache'},
            'text_encode_edit': {'inputs': {'images.image_1': ['load_input_image', 0], 'negative_prompt': 'bad'}, 'class_type': 'TextEncodeQwenImage21'},
            'ksampler': {'inputs': {'seed': 7, 'steps': 2, 'positive': ['text_encode_edit', 0], 'latent_image': ['text_encode_edit', 2], 'model': ['qwen_cache', 0]}, 'class_type': 'KSampler'},
        }
        m, c = u.build_lora_chain(wf, active, ['unet_loader', 0], ['clip_loader', 0], check_disk=False)
        wf['qwen_cache']['inputs']['model'] = m
        self.assertEqual(c, ['clip_loader', 0])
        self.assertEqual(wf['lora_loader_1']['class_type'], 'LoraLoaderModelOnly')
        u.apply_acceleration_to_workflow(wf, active, steps=steps, cfg=cfg, sampler_name=sampler)
        # Sarvam-Tez requires KV cache off and shift_terminal=0.02
        self.assertNotIn('qwen_cache', wf)
        self.assertEqual(wf['turbo_sigmas']['inputs']['nodes'], '1.0, 0.5')
        self.assertEqual(wf['turbo_sigmas']['inputs']['shift_terminal'], 0.02)

        # Verify exact midpoint match with sarvam_tez.py (0.623013 @ 512x512, 0.656666 @ 1024x1024)
        fake_torch = types.ModuleType('torch')
        fake_torch.float32 = 'float32'
        fake_torch.Tensor = list
        fake_torch.tensor = lambda data, **kwargs: list(data)
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(u, 'get_engine_dir', return_value=tmp), \
             mock.patch.object(u.urllib.request, 'urlopen', side_effect=OSError('offline')), \
             mock.patch.dict(sys.modules, {'torch': fake_torch}):
            u.ensure_custom_nodes_installed()
            node_file = Path(tmp) / 'custom_nodes' / 'qwen_turbo_nodes.py'
            mod = types.ModuleType('qwen_turbo_nodes')
            exec(compile(node_file.read_text(encoding='utf-8'), str(node_file), 'exec'), mod.__dict__)
            class Lat512: shape = (1, 64, 32, 32)
            class Lat1024: shape = (1, 64, 64, 64)
            s512, = mod.QwenTurboSigmas().get_sigmas({'samples': Lat512()}, nodes='1.0, 0.5', base_shift=0.5, max_shift=0.9, shift_terminal=0.02)
            s1024, = mod.QwenTurboSigmas().get_sigmas({'samples': Lat1024()}, nodes='1.0, 0.5', base_shift=0.5, max_shift=0.9, shift_terminal=0.02)
            self.assertAlmostEqual(s512[1], 0.623013, places=5)
            self.assertAlmostEqual(s1024[1], 0.656666, places=5)
            self.assertEqual((s512[0], s512[2]), (1.0, 0.0))

        # Mutual exclusion + Cell 2 checkbox + all 12 dropdowns
        for other in (u.DMD2_2STEP_LORA_FILE, u.PRUNA_V02_6STEP_LORA_FILE):
            with self.assertRaisesRegex(ValueError, 'multiple acceleration'):
                u.collect_active_loras([(u.SARVAM_TEZ_2STEP_LORA_FILE, '', 1), (other, '', 1)])
        c2 = next(source(c) for c in self.nb['cells'] if source(c).startswith('# @title 2.'))
        self.assertIn('download_sarvam_tez_2step = False', c2)
        for cell in [c for c in self.nb['cells'] if source(c).startswith(('# @title 5.', '# @title 6.', '# @title 6B.'))]:
            src = source(cell)
            for slot in ('primary', 'secondary', 'tertiary', 'quaternary'):
                row = next(line for line in src.splitlines() if line.startswith(slot + '_lora = '))
                options = json.loads(row.split('# @param ', 1)[1])
                self.assertIn('Turbo: Sarvam-Tez v1.1 (2-Step · T2I)', options)


if __name__ == '__main__':
    unittest.main()
