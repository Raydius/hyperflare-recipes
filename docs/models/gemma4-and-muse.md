# Gemma 4 and Muse Spark recipes

## `gemma4`

- **Checkpoints and topology:** TP1, TP2, or TP4, 262,144-token context,
  128-token pages, default concurrency 4 (max 64), 4,096-token prefill chunks,
  `--prompt-logprobs`, and
  `SamplingDefaults(temperature=1.0, top_p=0.95, top_k=64)`:
  - Vision enabled by default (`--image-concurrency` up to `max_concurrency`,
    or `--language-model-only` to drop the vision tower and reclaim KV capacity):
    `gemma-4-26b-a4b` (48.1 GiB), `gemma-4-26b-a4b-nvfp4` (`nvidia/`, 17.5 GiB),
    `gemma-4-31b` (58.3 GiB), `gemma-4-31b-nvfp4` (`nvidia/`, 30.4 GiB).
  - Text-only by default (16-layer clipped-linear `E2B`/`E4B` and unified `12B`
    vision towers are not yet parameterized; `--image-concurrency` is rejected):
    `gemma-4-e2b` (9.5 GiB), `gemma-4-e4b` (14.9 GiB), `gemma-4-e4b-nvfp4`
    (`unsloth/`, 7.6 GiB), `gemma-4-12b` (22.3 GiB), `gemma-4-12b-nvfp4`
    (`unsloth/`, 8.7 GiB).
- **Speculation:** Rectangular verification defaulting to 5 drafts (max 7) with
  `google/gemma-4-*-it-assistant` (pinned in
  `hyperflare_recipes/recipes/gemma4/config.py`, or local `assistant/`
  directory). Default target-token capacity derives from
  `max(padded_concurrency, draft_tokens + 1)` (6 rows at default concurrency 4:
  5 drafts at batch 1, 1 at batch 2, width-one at batch 4).
- **Templates:** Always fetches Google's canonical templates by hidden size
  rather than publisher-bundled templates (see
  [sampling and frontend assets](../model-development.md#sampling-and-frontend-assets)).
- **Flags and sliding KV storage:** Non-shared sliding-window layers store
  history in fixed-size per-continuation circular rings (`405 MiB`/row in FP8
  E4M3 or `810 MiB`/row in BF16 on 31B TP1), keeping paged KV storage
  global-only (`5 MiB`/page in FP8 E4M3 or `10 MiB`/page in BF16 on 31B TP1).
  `--kv-cache-dtype {fp8,bf16}` selects FP8 E4M3 (default) or native 16-bit
  BF16 KV storage, avoiding FP8 KV quantization error at 2× KV byte cost and
  reducing fixed-memory paged-KV token and snapshot-slot capacity by ~51%
  (on 31B NVFP4 TP1 at ~62.8 GiB cache: `6,108` pages / `781,824` tokens /
  `75` snapshot slots in BF16 vs `12,544` / `1,605,632` / `154` in FP8).
  `--packed-prefill` and `--mixed-prefill` are rejected with circular
  sliding-window KV; `--native-dense-activations` remains available.
- **Checkpoint admission:** Nonempty `baseten_modeling_overrides` are rejected
  during replacement resolution and configuration validation. The causal recipe
  does not support slot-decision or other custom modeling semantics.

## `muse_spark` (`muse-spark-open-nvfp4`)

- **Checkpoint and topology:** `meta-models/Muse-Spark-Open-816B-A42B-NVFP4@4239e4db`
  (496.4 GiB stored / 507.9 GiB device, TP8 on SM120, 262,144-token context,
  128-token pages, text-only — image/audio/video not prepared, concurrency 4
  max 4, 4,096-token prefill chunks, `--prompt-logprobs`). Sampling follows the
  model card (`temperature=1.0`, `top_p=1.0`, `top_k=-1` — overriding
  `generation_config.json`'s `top_k=64`).
- **Speculation (`nvidia/Muse-Spark-Open-816B-A42B-DFlash2@fbec887a`):** 5-layer
  BF16 DFlash2 draft (~1.49 GiB/rank at TP8) tapping layers 3/19/31/47/59 with
  2,048-token unit-scale FP8 E4M3 sliding windows; defaults to 7 drafts, 32
  packed target rows, and 64-graph budget (49 packed + 3 width-one graphs at
  concurrency 4).
- **Template and reasoning:** Applies
  `hyperflare_recipes/recipes/muse_spark/assets/chat_template.patch.json`;
  reasoning effort accepts `low`, `medium`, `high`, `xhigh` (template default
  `xhigh`). Native recipient headers route `self` to reasoning, `commentary`/
  `user` to content, and tool recipients through ATEM function calls
  (`<|eom|>` separates messages; `<|eot|>` / `<|end_of_text|>` terminate).
- **Flags:** `--packed-prefill` (opt-in text-only packed `TERMINAL_PREFILL`),
  `--mixed-prefill` (ordinary width-1 and speculative Assistant MTP `width > 1`
  `MIXED` graphs), and `--native-dense-activations`.

## `muse_glimmer_nvfp4` (`muse-glimmer-30b-nvfp4`)

The `muse-glimmer-30b-nvfp4` alias selects
[`original-el8/Muse-Glimmer-30B-NVFP4`](https://huggingface.co/original-el8/Muse-Glimmer-30B-NVFP4)
at revision `b47e1e9f77d9a86e18cda5e318c68c632a7fbe59`. The recipe is
`muse_glimmer_nvfp4`; the name states the checkpoint's uniform NVFP4 (W4A4)
design, as distinct from the mixed-precision `nvidia/Muse-Glimmer-30B-NVFP4`
recipe upstream. Preparation uses one
SM120 GPU, the checkpoint's NVFP4 text projections (q/k/v fused, the attention
gate as its own projection, mlp gate/up fused; the ModelOpt `config_groups`
metadata selects them and the `model-inputscales.safetensors` shard is read
through the checkpoint index), FP8 E4M3 KV storage, a 1,048,576-token declared context (native 131,072; no
rope scaling — the sliding layers are bounded at 2048 and the full layers carry
no positional encoding; `--max-context-tokens` serves a smaller window),
eight concurrent requests by default and up to sixteen with
`--max-concurrency 16` (a lone request may reach the full 1,048,576 tokens;
with every admitted request active each is guaranteed the pages the GPU holds ÷
concurrency × 128 tokens, reported by the export's `Allocate cache` line), and
4096-token prefill chunks. The 52 layers alternate
39 sliding-window layers (2048 tokens, rope 500000) with 13 full-context layers
without positional encoding; the sigmoid attention gate multiplies the raw
attended value, the four per-layer norms are centered RMS norms, and the head
applies `output_multiplier` then 20·tanh(x/20) softcapping. The vision tower is
prepared by default: up to four 32 MiB images per request through the
`windowed_patch` image profile and windowed image layout (Glimmer's `smart_resize` grid at factor 28 under
4096 merged tokens, antialiased Lanczos resampling, window-ordered patches in
32×32-patch cells, four-tap bilinear position-table interpolation), 37 window and
13 full vision layers, a 2×2 pixel shuffle, and the adapter and projection,
injected at `<|patch|>` positions between `<|image_start|>` and `<|image_end|>`.
Video parts (`<|video|>`) are rejected; `--language-model-only` prepares text alone.

DFlash drafting uses
[`z-lab/Muse-Glimmer-30B-DFlash2`](https://huggingface.co/z-lab/Muse-Glimmer-30B-DFlash2)
at revision `b54ffdd11fa9cfe2af370012e5763d492c904128`. Preparation downloads
its configuration and weights into the configured Hugging Face hub cache. The
five-layer BF16 DFlash2 draft, fine-tuned from the first-party drafter, runs
sixteen-token blocks with fifteen proposed tokens: context projected from target
layers 1, 13, 25, 37, and 49 through `fc` and `hidden_norm`, 2048-token sliding
attention, mask token 201818, two-tap grouped convolutions (kernel 2, group 16)
before each attention and MLP, a rank-256 top-16 candidate selector, and the
target's output multiplier and softcap applied to the draft head. Target and
draft histories use unit-scale FP8 E4M3 storage. The default packed catalog holds
64 speculative rounds across batches one, two, four, and eight (one through
sixteen at `--max-concurrency 16`) with up to 128 packed target rows; `--mtp-draft-tokens N` selects zero through fifteen proposals, and
`--no-mtp` skips the draft download, weights, state, and speculative graphs.

Draft weights occupy 5,544,328,424 bytes. Each continuation row occupies
62,914,560 bytes with draft history or 41,943,040 bytes with `--no-mtp`; each
128-token paged KV block occupies 851,968 bytes. The export inventory on an RTX
PRO 6000 reports 28,885.60 MiB of resident weights (text, vision tower, and
drafter) and 4,617,488,302 bytes of graph scratch, capture pool, vision arena,
owned tensors, and graph I/O, which the recipe declares as its rank-one costs.

Sampling defaults carry over from Muse Spark, since the model card recommends
none: temperature 1.0, top-p 1.0, and top-k disabled. The chat template's
`reasoning_strength`, `knowledge_cutoff`, and `current_date` keep their template
defaults and are set through `chat_template_kwargs`.

Ignition applies `hyperflare_recipes/recipes/muse_glimmer_nvfp4/assets/chat_template.patch.json`
to the downloaded checkpoint template; the frontend otherwise matches Muse
Spark's recipient headers, ATEM tools, and end markers.

```sh
.venv/bin/ignition export muse-glimmer-30b-nvfp4 --gpus 0 --prompt-logprobs
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/muse-glimmer-tp1.safetensors
flare/target/release/flare run /data/flare-runtime/muse-glimmer-tp1.safetensors --gpus 0
# against the console-served instance (no container of its own); --image/--package/--publisher-keys/--trust-store serve one instead
.venv/bin/python -m qualify.long_context_passkey --base-url http://127.0.0.1:8100 --output qualify/results/glimmer-passkey --model-id Muse-Glimmer-30B \
    --lengths 100000,200000,320000,520000,1000000 --tokens-per-record 56.54 \
    --template-kwargs '{"reasoning_strength": "low"}' --max-tokens 256 --timeout 1800
```
