"""Tests for the December 2026 architecture presets, inspector rules, sublayer baking and graph patches."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lucid.config import ProjectConfig
from lucid.edit import EditSpec, bake_safetensors, f32_to_bf16_bytes, read_safetensors_header, write_safetensors_file
from lucid.edit.bake import find_bake_targets
from lucid.edit.safetensors_io import hybrid_sublayer_blocks
from lucid.infra import apply_llama_cpp_patches, audit_llama_cpp_arch
from lucid.infra.lcpp_patch import KNOWN_PATCHES
from lucid.presets import inspect_safetensors_dir
from lucid.presets.models import PRESETS, resolve_preset_for_arch

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

# config.json model_type -> preset
MODEL_TYPES = {
    "eka_v1": "eka",
    "quokka": "quokka",
    "bienenelfe1": "bienenelfe1",
    "clover_moe": "clover-moe",
    "raon1_mini": "raon1",
    "raon1_nano": "raon1-nano",
    "ricursive": "ricursive",
    "minimax_m3_vl": "minimax-m3",
    "ernie5_5_moe": "ernie5_5_moe",
    "inkling2": "inkling2",
    "glm_loop": "glm-loop",
    "hy_v4_vl": "hy_v4",
    "kimi_k3": "kimi-k3",
    "kimi_k31": "kimi-k31",
    "lfm3": "lfm3",
    "spark2_5": "spark2_5",
    "dory2": "dory2",
    "muse_glimmer": "muse-glimmer",
    "nemochonk": "nemochonk",
}


def _bf16(W):
    return ("BF16", W.shape, f32_to_bf16_bytes(W))


class TestNewArchitectures(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rng = np.random.default_rng(7)

    def tearDown(self):
        self.tmp.cleanup()

    def _w(self, rows=32, cols=32):
        return self.rng.normal(0.0, 0.5, size=(rows, cols)).astype(np.float32)

    def _ckpt(self, name, tensors, config=None, params=None, filename="model.safetensors"):
        d = self.root / name
        d.mkdir()
        write_safetensors_file(d / filename, {k: _bf16(v) for k, v in tensors.items()})
        if config is not None:
            (d / "config.json").write_text(json.dumps(config))
        if params is not None:
            (d / "params.json").write_text(json.dumps(params))
        return d

    def _edit(self, n_layer, comps, dim=32):
        Q, _ = np.linalg.qr(self.rng.normal(size=(dim, 1)))
        return EditSpec(Q=Q.astype(np.float32), scales=np.ones((n_layer, len(comps)), np.float32), comps=comps)

    def test_model_types_resolve(self):
        for model_type, preset in MODEL_TYPES.items():
            with self.subTest(model_type=model_type):
                self.assertEqual(resolve_preset_for_arch(model_type), preset)
                self.assertTrue(PRESETS.get(preset).components)

    def test_new_recipes_load(self):
        for name, preset, n_layer in (
            ("muse_glimmer_30b", "muse-glimmer", 52),
            ("nemochonk_nano", "nemochonk", 40),
            ("nemochonk_flash", "nemochonk", 52),
        ):
            cfg = ProjectConfig.load(EXAMPLES / f"{name}.toml")
            self.assertEqual(cfg.model.n_layer, n_layer)
            comps = [c["name"] for c in PRESETS.get(preset).components]
            self.assertEqual(cfg.model.component_names(), comps)
            self.assertFalse(cfg.bake.norm_preserving)

    def _nemochonk(self):
        # sublayers:  0:* 1:- | 2:M | 3:* 4:E   -> 3 blocks, the middle one without an FFN
        t = {f"layers.{i}.attention.wo.weight": self._w() for i in (0, 2, 3)}
        t["layers.1.ffn.ffn.w2.weight"] = self._w()
        t["layers.4.shared_experts.w2.weight"] = self._w()
        t["layers.4.routed_expert_up_proj.weight"] = self._w(32, 16)
        t["layers.4.experts.0.w2.weight"] = self._w(16, 32)
        # same sublayer names, not part of the text decoder
        t["mtp_layers.0.attention.wo.weight"] = self._w()
        for i in range(3):
            t[f"vision_encoder.transformer.layers.{i}.attention.wo.weight"] = self._w()
            t[f"vision_encoder.transformer.layers.{i}.feed_forward.w2.weight"] = self._w()
        params = {"dim": 32, "n_layers": 5, "hybrid_layer_pattern": "*-M*E"}
        return t, self._ckpt("nemo", t, params=params, filename="consolidated.safetensors")

    def test_nemochonk_sublayers_bake_by_block(self):
        tensors, src = self._nemochonk()
        self.assertEqual(hybrid_sublayer_blocks(src), [0, 0, 1, 2, 2])

        rep = inspect_safetensors_dir(src)
        self.assertEqual((rep.suggested_preset, rep.n_layer, rep.n_embd), ("nemochonk", 3, 32))

        edit = self._edit(3, ["attn", "mlp", "rup"])
        cfg = rep.to_project_config()
        _, targets = find_bake_targets(src, edit, model_cfg=cfg.model)
        self.assertEqual(
            {(n, il, edit.comps[ci]) for n, il, ci, _ in targets},
            {
                ("layers.0.attention.wo.weight", 0, "attn"),
                ("layers.1.ffn.ffn.w2.weight", 0, "mlp"),
                ("layers.2.attention.wo.weight", 1, "attn"),
                ("layers.3.attention.wo.weight", 2, "attn"),
                ("layers.4.shared_experts.w2.weight", 2, "mlp"),
                ("layers.4.routed_expert_up_proj.weight", 2, "rup"),
            },
        )

        out = self.root / "nemo-out"
        shutil.copytree(src, out)
        bake_safetensors(out, edit, model_cfg=cfg.model, bake_cfg=cfg.bake)
        edited = {n for n, *_ in targets}
        p_in, p_out = src / "consolidated.safetensors", next(out.glob("*.safetensors"))
        (h_in, s_in), (h_out, s_out) = read_safetensors_header(p_in), read_safetensors_header(p_out)
        b_in, b_out = p_in.read_bytes(), p_out.read_bytes()
        for name in tensors:
            i0, i1 = h_in[name]["data_offsets"]
            o0, o1 = h_out[name]["data_offsets"]
            same = b_in[s_in + i0 : s_in + i1] == b_out[s_out + o0 : s_out + o1]
            self.assertEqual(same, name not in edited, name)

    def test_unknown_sublayer_symbol_is_rejected(self):
        d = self._ckpt("bad", {"layers.0.attention.wo.weight": self._w()}, params={"hybrid_layer_pattern": "*-X"})
        with self.assertRaises(ValueError):
            hybrid_sublayer_blocks(d)

    def test_single_mixer_layers_tolerated_but_real_gaps_raise(self):
        layers = {
            "model.layers.0.self_attn.o_proj.weight": self._w(),
            "model.layers.1.mlp.down_proj.weight": self._w(),
        }
        edit = self._edit(2, ["attn", "mlp"])
        _, targets = find_bake_targets(self._ckpt("alt", layers), edit)
        self.assertEqual(len(targets), 2)

        # layer 1 does have an attention sublayer, but its writer is not one we know
        layers["model.layers.1.self_attn.mystery_out.weight"] = self._w()
        with self.assertRaises(RuntimeError):
            find_bake_targets(self._ckpt("gap", layers), edit)

    def test_draft_and_vision_layers_are_not_counted(self):
        t = {}
        for i in range(2):
            t[f"model.layers.{i}.self_attn.o_proj.weight"] = self._w()
            t[f"model.layers.{i}.mlp.down_proj.weight"] = self._w()
        for i in range(6):
            t[f"vision_tower.layers.{i}.self_attn.o_proj.weight"] = self._w()
        t["model.mtp_layers.0.self_attn.o_proj.weight"] = self._w()
        d = self._ckpt("lfm", t, {"model_type": "lfm3", "num_hidden_layers": 2, "hidden_size": 32})
        rep = inspect_safetensors_dir(d)
        self.assertEqual((rep.suggested_preset, rep.n_layer), ("lfm3", 2))
        _, targets = find_bake_targets(d, self._edit(2, ["attn", "mlp"]))
        self.assertTrue(all(n.startswith("model.layers.") for n, *_ in targets))
        self.assertEqual(len(targets), 4)

    def test_kimi_outer_arch_wins_over_inner_text_config(self):
        t = {"language_model.model.layers.0.self_attn.o_proj.weight": self._w()}
        d = self._ckpt("kimi", t, {
            "model_type": "kimi_k31",
            "text_config": {"model_type": "kimi_linear", "num_hidden_layers": 1, "hidden_size": 32},
        })
        self.assertEqual(inspect_safetensors_dir(d).suggested_preset, "kimi-k31")

    def test_packed_expert_and_partial_loop_warnings(self):
        t = {
            "model.layers.0.self_attn.o_proj.weight": self._w(),
            "model.layers.0.mlp.shared_experts.down_proj.weight": self._w(),
            "model.layers.0.mlp.experts.0.down_proj.weight_packed": self._w(),
        }
        base = {"num_hidden_layers": 1, "hidden_size": 32}
        rep = inspect_safetensors_dir(self._ckpt("mm", t, {"model_type": "minimax_m3_vl", **base}))
        self.assertTrue(any("packed MXFP4" in w for w in rep.warnings))
        rep = inspect_safetensors_dir(self._ckpt("loop", t, {"model_type": "lfm3", "loop_cycles": 2, **base}))
        self.assertTrue(any("Partially looped" in w for w in rep.warnings))

    def test_graph_patches_apply_once(self):
        for key in ("hy_v4", "kimi-k3", "kimi-k31", "lfm3", "raon1", "nemochonk"):
            with self.subTest(arch=key):
                root = self.root / f"lcpp-{key}"
                ops = KNOWN_PATCHES[key]
                cpp = root / ops[0].file_rel
                cpp.parent.mkdir(parents=True)
                cpp.write_text("".join(op.old for op in ops), encoding="utf-8")
                apply_llama_cpp_patches(root, key)
                patched = cpp.read_text(encoding="utf-8")
                self.assertIn('"ffn_inp"', patched)
                msgs = apply_llama_cpp_patches(root, key)
                self.assertTrue(all("already applied" in m for m in msgs))
                self.assertEqual(cpp.read_text(encoding="utf-8"), patched)
        self.assertIs(KNOWN_PATCHES["mistral_large5"], KNOWN_PATCHES["nemochonk"])

    def test_audit_flags_raw_latent_up_projection(self):
        cpp = self.root / "x.cpp"
        cpp.write_text(
            'cb(cur, "ffn_inp", il);\ncur = build_lora_mm(model.layers[il].wo, cur);\n'
            "cur = ggml_mul_mat(ctx0, layer.ffn_latent_up, cur);\nbuild_ffn(cur);\n"
        )
        res = audit_llama_cpp_arch(cpp)
        self.assertTrue(res.has_lora_attn_routing)
        self.assertEqual(len(res.raw_wo_mul_mat_lines), 1)
        self.assertFalse(res.ok)


if __name__ == "__main__":
    unittest.main()
