"""Tests for Hugging Face Jobs support, UV script generation, and Hub push-to-hub workflow."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from lucid import (
    HF_JOB_FLAVORS,
    HFJobSpec,
    build_auto_config,
    cancel_hf_job,
    inspect_hf_job,
    is_hf_repo_id,
    realign,
    render_hf_uv_script,
    run_hf_job,
    stream_hf_job_logs,
)
from lucid.auto import _copy_checkpoint_for_bake, _prepare_auto_prompts
from lucid.cli import main as cli_main
from lucid.edit import f32_to_bf16_bytes, write_safetensors_file
from lucid.infra.hf_jobs import (
    build_hf_job_command,
    build_hf_job_env,
    format_hf_cli_command,
    format_hf_flavors_table,
)
from test_auto import _FakeAutoClient, _write_planted_acts


class _FakeHfJobsApi:
    """In-process mock of huggingface_hub.HfApi supporting jobs + repo upload."""

    def __init__(self):
        self.submitted = []
        self.created_repos = []
        self.uploaded = []
        self.cancelled = []

    def run_job(self, *, image, command, env=None, secrets=None, flavor="a100-large", timeout=None, namespace=None):
        self.submitted.append({
            "image": image,
            "command": command,
            "env": env,
            "secrets": secrets,
            "flavor": flavor,
            "timeout": timeout,
            "namespace": namespace,
        })
        return SimpleNamespace(id="job-12345", url="https://huggingface.co/jobs/job-12345")

    def inspect_job(self, *, job_id, namespace=None):
        return SimpleNamespace(
            id=job_id,
            url=f"https://huggingface.co/jobs/{job_id}",
            flavor="a100-large",
            status=SimpleNamespace(stage="RUNNING", message="Running search"),
            created_at="2026-11-28T00:00:00Z",
        )

    def fetch_job_logs(self, *, job_id, namespace=None, follow=False):
        return iter([f"[{job_id}] Capturing activations...\n", f"[{job_id}] Pushed model!\n"])

    def cancel_job(self, *, job_id, namespace=None):
        self.cancelled.append((job_id, namespace))

    def create_repo(self, *, repo_id, repo_type="model", private=False, exist_ok=True):
        self.created_repos.append({"repo_id": repo_id, "repo_type": repo_type, "private": private, "exist_ok": exist_ok})

    def upload_folder(self, *, folder_path, repo_id, repo_type="model", commit_message=None):
        self.uploaded.append({
            "folder_path": Path(folder_path),
            "repo_id": repo_id,
            "repo_type": repo_type,
            "commit_message": commit_message,
            "files": sorted(p.name for p in Path(folder_path).iterdir()),
        })


class _FakeHfJobsApiEnvironmentKwarg(_FakeHfJobsApi):
    """Variant whose run_job uses `environment=` instead of `env=` (older/newer huggingface_hub compat)."""

    def run_job(self, *, image, command, environment=None, secrets=None, flavor="a100-large", timeout=None, namespace=None):
        return super().run_job(
            image=image,
            command=command,
            env=environment,
            secrets=secrets,
            flavor=flavor,
            timeout=timeout,
            namespace=namespace,
        )


class TestHFJobs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rng = np.random.default_rng(42)

    def tearDown(self):
        self.tmp.cleanup()

    def test_repo_id_validation_and_spec_builders(self):
        self.assertTrue(is_hf_repo_id("Qwen/Qwen3-8B"))
        self.assertFalse(is_hf_repo_id("./local/model"))
        self.assertFalse(is_hf_repo_id("/abs/path/model"))
        self.assertFalse(is_hf_repo_id("model.gguf"))
        self.assertFalse(is_hf_repo_id("just-one-segment"))

        with self.assertRaises(ValueError):
            HFJobSpec("./local", "user/out")
        with self.assertRaises(ValueError):
            HFJobSpec("Qwen/Qwen3-8B", "not-a-repo")

        spec = HFJobSpec(
            source_model="Qwen/Qwen3-8B",
            dest_repo="alice/Qwen3-8B-Lucid",
            flavor="l40sx1",
            timeout="3h",
            budget="fast",
            task="noslop",
            include_cn=True,
            load_in_4bit=True,
            private=True,
            winsorize=0.005,
        )
        env = build_hf_job_env(spec)
        self.assertEqual(env["LUCID_SOURCE_MODEL"], "Qwen/Qwen3-8B")
        self.assertEqual(env["LUCID_DEST_REPO"], "alice/Qwen3-8B-Lucid")
        self.assertEqual(env["PYTHONUNBUFFERED"], "1")

        cmd = build_hf_job_command(spec)
        self.assertEqual(cmd[:2], ["bash", "-lc"])
        body = cmd[2]
        self.assertIn("bitsandbytes", body)
        self.assertIn("matplotlib", body)
        self.assertIn("--push-to-hub", body)
        self.assertIn("--private", body)
        self.assertIn("--load-in-4bit", body)
        self.assertIn("--include-cn", body)
        self.assertIn("--task noslop", body)

        cli_str = format_hf_cli_command(spec)
        self.assertIn("hf jobs run", cli_str)
        self.assertIn("l40sx1", cli_str)
        self.assertIn("HF_TOKEN", cli_str)

        uv_script = render_hf_uv_script(spec)
        self.assertIn("# /// script", uv_script)
        self.assertIn("bitsandbytes", uv_script)
        self.assertIn("alice/Qwen3-8B-Lucid", uv_script)
        compile(uv_script, "lucid_hf_job.py", "exec")

        self.assertGreaterEqual(len(HF_JOB_FLAVORS), 8)
        self.assertIn("a100-large", format_hf_flavors_table())

    def test_submit_inspect_logs_cancel_and_env_kwarg_compat(self):
        for api_cls in (_FakeHfJobsApi, _FakeHfJobsApiEnvironmentKwarg):
            api = api_cls()
            handle = run_hf_job(
                "Qwen/Qwen3-8B",
                "alice/Qwen3-8B-Lucid",
                flavor="a100-large",
                timeout="2h",
                budget="fast",
                load_in_4bit=True,
                private=True,
                namespace="alice-org",
                token="hf_secret_test_token",
                api=api,
            )
            self.assertEqual(handle.job_id, "job-12345")
            self.assertEqual(handle.url, "https://huggingface.co/jobs/job-12345")
            self.assertEqual(len(api.submitted), 1)
            sub = api.submitted[0]
            self.assertEqual(sub["flavor"], "a100-large")
            self.assertEqual(sub["timeout"], "2h")
            self.assertEqual(sub["namespace"], "alice-org")
            self.assertEqual(sub["secrets"], {"HF_TOKEN": "hf_secret_test_token"})
            self.assertEqual(sub["env"]["LUCID_DEST_REPO"], "alice/Qwen3-8B-Lucid")

        api = _FakeHfJobsApi()
        info = inspect_hf_job("job-12345", api=api)
        self.assertEqual(info["stage"], "RUNNING")
        logged = []
        lines = stream_hf_job_logs("job-12345", follow=True, api=api, print_fn=logged.append)
        self.assertEqual(len(lines), 2)
        self.assertEqual(logged, lines)
        cancel_hf_job("job-12345", namespace="alice-org", api=api)
        self.assertEqual(api.cancelled, [("job-12345", "alice-org")])

    def test_cli_hf_job_shorthand_dry_run_emit_script_and_flavors(self):
        self.assertEqual(cli_main(["hf-job", "flavors"]), 0)
        self.assertEqual(
            cli_main([
                "hf-job",
                "Qwen/Qwen3-8B",
                "alice/Qwen3-8B-Lucid",
                "--flavor", "l40sx1",
                "--budget", "fast",
                "--dry-run",
            ]),
            0,
        )
        script_out = self.root / "job_runner.py"
        self.assertEqual(
            cli_main([
                "hf-job",
                "Qwen/Qwen3-8B",
                "alice/Qwen3-8B-Lucid",
                "--load-in-4bit",
                "--private",
                "--emit-script", str(script_out),
            ]),
            0,
        )
        self.assertTrue(script_out.exists())
        text = script_out.read_text(encoding="utf-8")
        self.assertIn("Qwen/Qwen3-8B", text)
        self.assertIn("alice/Qwen3-8B-Lucid", text)
        compile(text, str(script_out), "exec")

    def test_copy_checkpoint_for_bake_preserves_symlinked_cache_blobs(self):
        blobs = self.root / "blobs"
        blobs.mkdir()
        touched_blob = blobs / "blob_touched"
        untouched_blob = blobs / "blob_untouched"
        touched_blob.write_bytes(b"ORIGINAL_TOUCHED")
        untouched_blob.write_bytes(b"ORIGINAL_UNTOUCHED")

        snap = self.root / "snapshot"
        snap.mkdir()
        os.symlink(touched_blob, snap / "shard1.safetensors")
        os.symlink(untouched_blob, snap / "shard2.safetensors")

        dst = self.root / "baked"
        _copy_checkpoint_for_bake(snap, dst, touched_shards={"shard1.safetensors"})

        # Mutating the touched shard in dst must NEVER mutate the HF cache blob
        (dst / "shard1.safetensors").write_bytes(b"MODIFIED_TOUCHED")
        self.assertEqual(touched_blob.read_bytes(), b"ORIGINAL_TOUCHED")
        self.assertEqual((dst / "shard2.safetensors").read_bytes(), b"ORIGINAL_UNTOUCHED")

    def test_realign_push_to_hub_uploads_baked_model_and_card_frontmatter(self):
        R, C = 32, 32
        ckpt = self.root / "hf_local"
        ckpt.mkdir()
        W = self.rng.normal(0.0, 0.4, size=(R, C)).astype(np.float32)
        write_safetensors_file(ckpt / "model.safetensors", {
            "model.layers.0.self_attn.o_proj.weight": ("BF16", (R, C), f32_to_bf16_bytes(W)),
            "model.layers.0.mlp.down_proj.weight": ("BF16", (R, C), f32_to_bf16_bytes(W)),
            "model.layers.1.self_attn.o_proj.weight": ("BF16", (R, C), f32_to_bf16_bytes(W)),
            "model.layers.1.mlp.down_proj.weight": ("BF16", (R, C), f32_to_bf16_bytes(W)),
        })
        (ckpt / "config.json").write_text(json.dumps({"model_type": "llama", "num_hidden_layers": 2, "hidden_size": R}))

        wdir = self.root / "work_push"
        cfg = build_auto_config(ckpt, budget="fast", work_dir=wdir)
        cfg.model.source_repo = "Qwen/Qwen3-8B"
        cfg.search.n_trials = 4
        cfg.search.sampler = "simple"

        bad = [f"BAD_prompt_{i}" for i in range(6)]
        good = [f"GOOD_prompt_{i}" for i in range(6)]
        data_dir = _prepare_auto_prompts(cfg, ckpt, wdir / "data", bad_prompts=bad, good_prompts=good)
        _write_planted_acts(wdir / "acts.f32", data_dir / "capture.jsonl", n_layer=2, n_embd=R, rng=self.rng)

        fake_api = _FakeHfJobsApi()
        res = realign(
            ckpt,
            backend="hf_torch",
            work_dir=wdir,
            bad_prompts=bad,
            good_prompts=good,
            config=cfg,
            client=_FakeAutoClient(),
            push_to_hub="alice/Qwen3-8B-Lucid",
            hub_private=True,
            hub_api=fake_api,
        )
        self.assertEqual(res.pushed_repo_url, "https://huggingface.co/alice/Qwen3-8B-Lucid")
        self.assertEqual(len(fake_api.created_repos), 1)
        self.assertTrue(fake_api.created_repos[0]["private"])
        self.assertEqual(len(fake_api.uploaded), 1)
        uploaded_files = fake_api.uploaded[0]["files"]
        self.assertIn("model.safetensors", uploaded_files)
        self.assertIn("realignment-edit.npz", uploaded_files)
        self.assertIn("README.md", uploaded_files)

        card_text = res.card_path.read_text(encoding="utf-8")
        self.assertIn("base_model: Qwen/Qwen3-8B", card_text)
        self.assertIn("- lucid", card_text)
        self.assertIn("https://github.com/fakerybakery/lucid", card_text)
        if "stats.png" in uploaded_files:
            self.assertIn("stats.png", card_text)
        else:
            self.assertNotIn("stats.png", card_text)


if __name__ == "__main__":
    unittest.main()
