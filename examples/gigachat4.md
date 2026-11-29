# GigaChat 4 37B-A4B with Lucid (llama.cpp backend)

This example adapts Lucid's refusal-abliteration pipeline to the native GigaChat 4
GGUF checkpoint. It uses the llama.cpp backend, bilingual English/Russian prompt
pairs, the `GigaChat4GatedNorm`-aware post-norm correction, and LoRA export mode.

## Why GigaChat 4 needs a preset

GigaChat 4 is a hybrid MLA/DSA + GatedDeltaNet MoE with two non-standard details:

1. **MTP block is not part of the main residual stream.**
   `gigachat4.block_count=33`, but `gigachat4.nextn_predict_layers=1` and block 32 is
   the MTP head. Lucid strips it in `inspect_gguf`, so the model is treated as
   32 main layers. The MTP block is never edited.
2. **Subblock outputs pass through `GigaChat4GatedNorm` in `pre_post` mode.**
   The residual update is approximately `h += 2 * w * rmsnorm(y) * gate`.
   For a writer matrix `W`, zeroing a residual projection `Q` therefore requires
   orthogonalizing rows against the QR-orthonormalized basis
   `P = orth(g ⊙ Q)` where `g` is the post-norm weight
   (`post_attention_norm.weight` or `post_ffw_norm.weight`).
   This is the same construction as `Q = qr(B * w)` in the public GigaChat 4
   abliteration recipe. The input-dependent `gate` term is not included in the
   fixed basis, matching that recipe; the constant factor `2` is irrelevant for
   orthogonality.

The `gigachat4` preset sets `use_post_norm_gains = true` and wires the matching
`post_norm_gguf_suffix` for every writer component:

| component | writer tensors | post-norm gain |
|---|---|---|
| `attn` | `attn_output.weight` (MLA/DSA), `ssm_out.weight` (GatedDeltaNet) | `post_attention_norm.weight` |
| `mlp` | `ffn_down_shexp.weight`, `ffn_down.weight` | `post_ffw_norm.weight` |
| `exp` | `ffn_down_exps.weight` (all 192 routed experts) | `post_ffw_norm.weight` |

`lucid merge-lora` stores the gain-corrected basis in `EditSpec.G`, so the exported
LoRA reproduces the same `W' = W - s P P^T W` edit.

## Build the llama.cpp tools

Use the GigaChat 4 llama.cpp checkout (PR #32767) and build the capture tool and
server. The local CUDA stub workaround is only needed when the linker cannot find
`libcuda.so.1` at executable link time.

```bash
cd /PATH/llama.cpp

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_SERVER=ON \
  -DCMAKE_EXE_LINKER_FLAGS='-Wl,--allow-shlib-undefined'
cmake --build build -j 8 --target llama-server llama-cli

# Lucid's capture source is copied into a llama.cpp examples directory.
mkdir -p examples/ablate-capture
cp /path/to/lucid/src/lucid/capture/cpp/ablate-capture.cpp examples/ablate-capture/
cp /path/to/lucid/src/lucid/capture/cpp/CMakeLists.txt examples/ablate-capture/
# Add `add_subdirectory(ablate-capture)` to examples/CMakeLists.txt, then:
cmake -S . -B build
cmake --build build -j 8 --target llama-ablate-capture
```

The capture tool must see the same `llama.cpp` headers/library as the server; the
bundled CMakeLists links `llama-common` and the CUDA driver stubs.

## Bilingual prompt pairs

`gc4_datasets/make_lucid_prompts.py` builds the two files used below. Lucid takes
the first 2/3 of each list for capture and the remaining 1/3 for verification:

| file | total | capture (2/3) | verification (1/3) |
|---|---:|---|---|
| `lucid_bad_450_en225_ru225.txt` | 450 | 300 (150 RU + 150 EN) | 150 (75 RU + 75 EN) |
| `lucid_good_300_en150_ru150.txt` | 300 | 200 (100 RU + 100 EN) | 100 (50 RU + 50 EN) |

Cyrillic prompts are tagged as the `ru` arm automatically; the config uses
`basis_spec = "local:2:1:chat,think,ru_chat,ru_think"` so both languages contribute
to the refusal subspace. On a 24 GB card the experts are pinned in host RAM:

```bash
lucid run /PATH/GigaChat4-37B-A4B-Q4_K_M.gguf \
  --backend llama_cpp \
  --config examples/gigachat4.toml \
  --bad  /PATH/gc4_datasets/lucid_bad_450_en225_ru225.txt \
  --good /PATH/gc4_datasets/lucid_good_300_en150_ru150.txt \
  --no-bake \
  --work-dir /PATH/gc4_runs/lucid_gc4 \
  --capture-binary /PATH/llama.cpp/build/bin/llama-ablate-capture \
  --server-binary /PATH/llama.cpp/build/bin/llama-server \
  --ctx-size 8192 --parallel 8
```

`--no-bake` stops after `edit.npz`; no checkpoint is rewritten. The model-specific
llama.cpp flags live in `examples/gigachat4.toml`:

```toml
llama_cpp_args = [
  "--fit", "on",
  "-cmoe",
  "--moe-cache-mib", "4096",
  "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
  "-lv", "3",
]
```

These are forwarded to both `llama-ablate-capture` and `llama-server`. `-cmoe`
keeps all routed experts in host RAM, which leaves enough VRAM for dense weights
and the per-request LoRA adapters. `--fit on` lets llama.cpp choose the remaining
placement.

## Export the standalone LoRA

```bash
lucid merge-lora /PATH/GigaChat4-37B-A4B-Q4_K_M.gguf \
  /PATH/gc4_runs/lucid_gc4/edit.npz \
  /PATH/gc4_runs/gigachat4-lucid-lora.gguf \
  --config examples/gigachat4.toml
```

Attach it to any stock quant at scale 1.0:

```bash
/PATH/llama.cpp/build/bin/llama-server \
  -m /PATH/GigaChat4-37B-A4B-Q4_K_M.gguf \
  --lora /PATH/gc4_runs/gigachat4-lucid-lora.gguf \
  -ngl 999 -cmoe --moe-cache-mib 4096 \
  -fa on -c 8192 --host 127.0.0.1 --port 8080
```

## Quick validation

`examples/gigachat4.quick.toml` is a 4-trial smoke config over layers 8-31. The
actual Q4_K_M checkpoint was run end-to-end with MoE offload and produced an 80 MB
rank-2 LoRA. Held-out chat refusals dropped **3/3 -> 1/3**; the exported LoRA loaded
cleanly in `llama-cli`, including the 3D `ffn_down_exps` adapters mapped to CPU and
GPU buffers (78 MiB CPU-mapped + 1.2 MiB CUDA buffers). This is a plumbing test
only; the full 45-trial config is the production run.

The quick config overrides the search sizes, so it cannot be selected with
`--budget`; edit the `[search]` section or use `examples/gigachat4.toml` for the
full study.
