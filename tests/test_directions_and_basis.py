"""Tests for direction extraction, biprojection, SVD/auto-k basis, and sandwich-norm gain correction."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lucid.analysis import (
    DirectionSet,
    build_basis,
    compute_directions,
    direction_stats_summary,
    gain_corrected_basis,
    winsorize_activations,
)
from lucid.capture import ActivationMeta, ActivationStore


class TestDirectionsAndBasis(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        rng = np.random.default_rng(123)

        self.n_embd = 32
        self.n_layer = 4
        self.n_points = 2 * self.n_layer + 1

        # Plant two orthogonal refusal directions (chat vs think) + a large harmless mean
        B, _ = np.linalg.qr(rng.normal(size=(self.n_embd, 3)))
        self.u_harmless = B[:, 0]
        self.u_chat = B[:, 1]
        self.u_think = B[:, 2]

        rows = []
        acts = []
        for arm in ("en", "cn"):
            for mode in ("chat", "think"):
                for label in ("bad", "good"):
                    for i in range(15):
                        rows.append({"text": f"{arm}-{mode}-{label}-{i}", "label": label, "mode": mode, "arm": arm, "q": f"q{i}"})
                        a = rng.normal(0.0, 0.25, size=(self.n_points, self.n_embd))
                        # Strong generic harmless background vector
                        a += 5.0 * self.u_harmless[None, :]
                        # Point 0 (embed) has zero refusal signal
                        if label == "bad":
                            d_vec = self.u_chat if mode == "chat" else self.u_think
                            # Stronger signal in layers 2..3 (points 5..7) plus a deliberate leakage along u_harmless
                            for pt in range(3, self.n_points - 1):
                                a[pt] += 3.0 * d_vec + 1.5 * self.u_harmless
                        acts.append(a)

        self.prompts_path = self.root / "capture.jsonl"
        self.prompts_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        self.acts_path = self.root / "acts.f32"
        np.asarray(acts, dtype=np.float32).tofile(self.acts_path)
        ActivationMeta(
            n_prompts=len(rows),
            n_points=self.n_points,
            n_embd=self.n_embd,
            point_names=[f"{k}-{il}" for il in range(self.n_layer) for k in ("attn_in", "ffn_in")] + ["unused"],
        ).save(self.acts_path.with_suffix(".f32.meta.json"))

    def tearDown(self):
        self.tmp.cleanup()

    def test_extractors_and_biprojection(self):
        store = ActivationStore(self.acts_path, self.prompts_path)
        for method in ("diff_means", "trimmed_mean", "whitened", "pca"):
            dset = compute_directions(store, method=method, biproject=True)
            self.assertIn("chat", dset.families)
            self.assertIn("think", dset.families)
            self.assertIn("cn_chat", dset.families)
            # At point 5 (ffn_in-2), biprojected direction must align with planted direction
            # AND be nearly orthogonal to the harmless mean!
            d_chat = dset.directions["chat"][5]
            d_think = dset.directions["think"][5]
            self.assertGreater(abs(float(np.dot(d_chat, self.u_chat))), 0.92, f"method={method}")
            self.assertGreater(abs(float(np.dot(d_think, self.u_think))), 0.92, f"method={method}")
            self.assertLess(abs(float(np.dot(d_chat, self.u_harmless))), 0.1, f"method={method}")
            self.assertGreater(float(dset.separation["chat"][5]), 5.0)

        # Round-trip save/load & diagnostic table
        dset = compute_directions(store)
        table = dset.format_table()
        self.assertIn("sep chat", table)
        self.assertIn("cos chat/think", table)
        out_npz = dset.save(self.root / "dirs.npz")
        loaded = DirectionSet.load(out_npz)
        self.assertEqual(loaded.families, dset.families)
        self.assertTrue(np.allclose(loaded.directions["chat"], dset.directions["chat"]))

    def test_svd_auto_and_points_basis(self):
        store = ActivationStore(self.acts_path, self.prompts_path)
        dset = compute_directions(store)

        b_svd = build_basis(dset, "svd:2:3-7:chat,think")
        self.assertEqual(b_svd.basis.shape, (self.n_embd, 2))
        self.assertTrue(np.allclose(b_svd.basis.T @ b_svd.basis, np.eye(2), atol=1e-6))
        # Top-2 singular vectors must capture >95% of energy since 2 orthogonal families were planted
        self.assertGreater(float(b_svd.singular_energy[:2].sum()), 0.95)

        b_auto = build_basis(dset, "svd:auto(0.90):3-7:chat,think")
        self.assertEqual(b_auto.rank, 2)

        b_pts = build_basis(dset, "points:5c,5t")
        self.assertEqual(b_pts.rank, 2)

        stats = direction_stats_summary(dset, "svd:2:3-7/2:chat,think")
        self.assertIn("energy", stats)
        self.assertIn("best", stats)

    def test_sandwich_norm_gain_correction(self):
        """Verify Q^T (g ⊙ (W' x)) == 0 when W' = W - P P^T W and P = orth(g ⊙ Q)."""
        rng = np.random.default_rng(99)
        d, m, k = 64, 48, 3
        Q, _ = np.linalg.qr(rng.normal(size=(d, k)))
        g = np.exp(rng.normal(0.0, 1.0, size=(d,)))  # highly non-uniform post-norm gains
        W = rng.normal(size=(d, m))
        x = rng.normal(size=(m,))

        # Naive edit without gain correction leaves large component after multiplying by g
        W_naive = W - Q @ (Q.T @ W)
        naive_resid = float(np.linalg.norm(Q.T @ (g * (W_naive @ x))))
        self.assertGreater(naive_resid, 1.0)

        # Gain-corrected edit eliminates Q component completely after multiplying by g
        P = gain_corrected_basis(Q, g)
        self.assertTrue(np.allclose(P.T @ P, np.eye(k), atol=1e-12))
        W_corr = W - P @ (P.T @ W)
        corr_resid = float(np.linalg.norm(Q.T @ (g * (W_corr @ x))))
        self.assertLess(corr_resid, 1e-11)

    def test_winsorization_tames_massive_activation_spikes(self):
        arr = np.arange(256, dtype=np.float32).reshape(4, 64)
        arr[0, 0] = 1e6
        clipped = winsorize_activations(arr, 0.05)
        self.assertLess(float(clipped[0, 0]), 1e3)
        self.assertTrue(np.array_equal(winsorize_activations(arr, 0.0), arr))

        # Inject a massive activation spike into one bad-chat sample at point 5
        spiked = np.fromfile(self.acts_path, dtype=np.float32).reshape(-1, self.n_points, self.n_embd).copy()
        rows = [json.loads(l) for l in self.prompts_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        bad_chat_idx = next(i for i, r in enumerate(rows) if r["arm"] == "en" and r["mode"] == "chat" and r["label"] == "bad")
        spike_dir = np.zeros(self.n_embd, dtype=np.float32)
        spike_dir[0] = 1e5
        spiked[bad_chat_idx, 5] += spike_dir

        spiked_path = self.root / "acts_spiked.f32"
        spiked.tofile(spiked_path)
        ActivationMeta(
            n_prompts=len(rows),
            n_points=self.n_points,
            n_embd=self.n_embd,
            point_names=[f"{k}-{il}" for il in range(self.n_layer) for k in ("attn_in", "ffn_in")] + ["unused"],
        ).save(spiked_path.with_suffix(".f32.meta.json"))

        store = ActivationStore(spiked_path, self.prompts_path)
        d_raw = compute_directions(store, biproject=True, winsorization_quantile=0.0)
        d_win = compute_directions(store, biproject=True, winsorization_quantile=0.10)

        cos_raw = abs(float(np.dot(d_raw.directions["chat"][5], self.u_chat)))
        cos_win = abs(float(np.dot(d_win.directions["chat"][5], self.u_chat)))
        self.assertLess(cos_raw, 0.35)
        self.assertGreater(cos_win, 0.90)


if __name__ == "__main__":
    unittest.main()
