# Raydius fork: recipe patch notes

This fork carries local recipes and recipe changes on top of
[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes).
It is the recipes half of the Raydius Flare fork; the core half is
[Raydius/flare-local-inference](https://github.com/Raydius/flare-local-inference).

- **Base:** upstream recipes `92d9f7f3f`, installed with upstream core
  `706fdae0f` (`v0.7.10`, one commit past the tag). The release is `v0.7.10-r1`. `main`
  mirrors upstream unchanged and `deploy` carries the fork's commits.
- **Core commit:** `pyproject.toml` names `ignition` by the core fork's URL and
  one exact commit, and `uv.lock` records it for `ignition` and
  `flare-heliopause`. A release carries the same tag, `vMAJOR.MINOR.PATCH-rN`,
  in both forks, and this fork's tagged commit locks the core fork's tagged commit.
- **FlashInfer:** upstream `local-inference-lab/flashinfer` `c0f8a318`, the
  `main` commit current at the move's lock that this fork pins; the fork carries no FlashInfer change.
- **Workflow:** the core fork's
  [FORK.md](https://github.com/Raydius/flare-local-inference/blob/deploy/FORK.md)
  specifies the branch model, the mirror sync, and the move to a newer upstream
  for both forks. Its
  [README](https://github.com/Raydius/flare-local-inference/blob/deploy/README.md)
  holds the full patch notes, including the core-side patches.
- **Open checks:** [docs/TODO.txt](docs/TODO.txt).

## Patches in this repository

Each verdict is judged against upstream recipes `92d9f7f3f` installed with core
`706fdae0f` (`v0.7.10`). "Kept" and "adapted" patches are absent from upstream;
an adapted patch was also fitted to an upstream mechanism on this base.

| Patch | Paths | Verdict |
|---|---|---|
| Elephant-1 recipe `elephant1` (alias `elephant-1-9b`) | `hyperflare_recipes/recipes/elephant1/`, `hyperflare_recipes/components/weights.py`, `gated_delta.py` | Kept: upstream `92d9f7f3f` has no `elephant1` and no `elephant-1-9b` alias |
| Elephant-1 trained block mask, prepared side | `hyperflare_recipes/recipes/elephant1/attention.py`, `contract.py`, `hyperflare_recipes/components/varlen_attention.py` | Adapted (re-export required for pre-`v0.8.0-r1` cores): core `#1140`, `#1336`, and `v0.8.0` `#1525` claimed `FrontendContract` fields 11, 12, and 13 for `speech`, `reasoning_effort`, and `encode`, moving `block_end_marker` to field 100; Elephant-1 packages exported before `v0.8.0-r1` (field 11, 12, or 13) are refused at load and need a new export |
| `--draft-model` folder for `qwen38` and `muse_glimmer` | `hyperflare_recipes/parameters.py` (`DraftModelParameters`), `hyperflare_recipes/recipes/qwen38/{recipe,decoder_state}.py`, `hyperflare_recipes/recipes/muse_glimmer/recipe.py` | Kept: upstream `92d9f7f3f` declares no `DraftModelParameters` and no `--draft-model` flag |
| Full 1M native context and BF16 KV cache default for `muse_glimmer` | `hyperflare_recipes/recipes/muse_glimmer/recipe.py` | Kept: upstream `6c3acae02` (#588) defaults `muse_glimmer` to 262,144 context and `fp8` KV for 32 GiB GPUs even though both checkpoints declare `max_position_embeddings: 1048576` and `bootstrap.py` supports 1,048,576; this fork defaults to 1,048,576 context and `bf16` KV (`--kv-cache-dtype fp8` stays available); 1M native context submitted upstream in [#654](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/654) |
| Schema-v2 runtime steering sidecar (`--steering-sidecar`) for `muse_glimmer` (upstream [PR #689](https://github.com/local-inference-lab/hyperflare-recipes/pull/689), `2c2ef761df2530d0c4410e8523d28cf5924d3c30`) | `hyperflare_recipes/recipes/muse_glimmer/{bootstrap,contract,decoder,recipe,weights}.py`, `.github/workflows/python-cpu.yml`, `docs/{TODO.txt,model-development.md,model-preparation.md,models/gemma4-and-muse.md}`, `tests/recipes/test_muse_glimmer_steering.py` | Temporary backport: upstream `92d9f7f3f` has no `--steering-sidecar` on `muse_glimmer`; CPU contract tests pass, and `local/flare-ignition:0.7.10-r2` (core `aacb8a89b`, recipes `2ecfec634`) exported and served `gb202-tp1-202612270139` on RTX PRO 6000 (SM120, 96 GB; NVFP4, BF16 KV, 15 DFlash2 draft tokens, concurrency 16, 1,048,576 context, 103 graphs, 41m 57s; 44,032 KV pages / 5,636,096 KV tokens / 715 snapshots / 22.60 GiB loaded; `steering_scale` 0.0 matched omitted top-5 first-token logprobs, 1.0 shifted logprobs on 5 prompts with coherent output, router header `x-flare-steering: on` returned `x-flare-steering-applied: 1.0`, prefix-cache isolation and vision passed at both scales, DFlash2 accepted 1.823 vs 1.879 drafts/round at 226.59 vs 225.60 tok/s; no side-by-side comparison against the unsteered BF16-KV core); drop at the next rebase once upstream merges PR #689 |
| MXFP8 and BF16 `muse_glimmer` checkpoints with calibrated FP8 KV scales, and `--online-mxfp8` (upstream [PR #785](https://github.com/local-inference-lab/hyperflare-recipes/pull/785), `7f3f575dceb2ed9fad72d72b1576e72700807969`) | `hyperflare_recipes/recipes/muse_glimmer/{attention,bootstrap,config,decoder,dflash,recipe,vision,weights}.py`, `hyperflare_recipes/components/window_attention.py`, `.github/workflows/python-cpu.yml`, `docs/{TODO.txt,model-preparation.md,models/gemma4-and-muse.md}`, `tests/recipes/test_muse_glimmer_mixed_precision.py` | Temporary backport: upstream recipes `2bbdfb347` refuses `original-el8/Muse-Glimmer-1.5-30B-NVFP4-MXFP8-QAD`. CPU tests pass; no SM120 GPU test, export or served request has run. Drop at the next base move once upstream merges PR #785 |
| NVFP4 embeddings and a per-tensor FP8 `lm_head` for `muse_glimmer` on one GPU | `hyperflare_recipes/recipes/muse_glimmer/{config,recipe,weights}.py`, `tests/recipes/{test_muse_glimmer,test_muse_glimmer_fp8_head}.py`, `docs/{TODO.txt,models/gemma4-and-muse.md}` | Kept: neither upstream `2bbdfb347` nor PR #785 accepts revision `b65c2b737` of the same checkpoint. Also lets cores exported with `--online-mxfp8` be rebuilt, and records that option only when it is on. CPU tests pass; no GPU test, export or served request has run |
| YaRN-scaled `qwen38` contexts with DFlash2 (`> 262,144` up to `1,048,576`) | `hyperflare_recipes/recipes/qwen38/recipe.py`, `hyperflare_recipes/recipes/qwen38/bootstrap.py`, `docs/models/qwen38.md` | Kept: upstream `92d9f7f3f` still calls `draft_config.validate_context(config.context)` at `recipes/qwen38/bootstrap.py:952`, whereas this fork removes the `qwen38` check while keeping `DFlash2Config.validate_context` intact |
| Elephant-1 and DFlash2 qualification tools | `qualify/elephant1_*.py`, `qualify/dflash2_*.py`, `qualify/long_context_passkey.py` | Kept: upstream `92d9f7f3f` carries none of these tools |
| Muse Glimmer 1.5 recipe `muse_glimmer_1_5_nvfp4` (and `muse_glimmer_nvfp4`) | | Retired (2026-12-21): dropped by operator decision during the move to upstream recipes `00a856af7`, superseded by upstream `6c3acae02` (#588), which adds the official `muse_glimmer` recipe (`muse-glimmer-1.5-30b-nvfp4`) using stock Helios `PATCH_MERGE_IMAGE_PREPARATION` and `BRACKETED_IMAGE_LAYOUT`. Core retains `WindowedPatch` load support so previously exported fork Glimmer 1.5 cores keep loading |
| `QuantizedProjection` bias metadata and W4A16 `PreparedPromptScoring` `a16` binding (PR #576) | | Retired (2026-12-21): merged upstream in `03145ef96` (#576) |
| Steering sidecar for Qwen3.8 (`--steering-sidecar`) | | Retired: dropped during the move to upstream recipes `8ce927aa` (2026-12-09), superseded by upstream `458ff567` (#108), which adds `hyperflare_recipes/components/steering.py` (277 lines), `hyperflare_recipes/recipes/qwen38/steering.py` (94), the `--steering-sidecar` flag (`recipes/qwen38/recipe.py:144`) and `tests/recipes/test_steering_sidecar.py` (1696 lines, 19 tests) for `qwen38` and `deepseek41`, including the row-sharded DMA prefill paths the fork's decoder refused; those three files on `deploy` are upstream's blobs, so the fork keeps no steering code or test, and no steered core has been exported or served |
| DSpark drafting and DaisyRose-27B in the dense Qwen recipe (`--speculative-method dspark`, alias `daisyrose-27b`) | | Retired: dropped by operator decision (2026-12-06) because Qwen3.8-27B dense checkpoint optimizations are no longer pursued; `qwen38_dense` (`bootstrap.py`, `config.py`, `contract.py`, `pool.py`, `recipe.py`, `weights.py`) and shared components (`rotary.py`, `dflash2_weights.py`, `dflash2.py`) equal the upstream `8ce927aa` blobs while `qwen38_dense/decoder.py` keeps the three Elephant-1 hooks |
| YaRN context for the dense Qwen recipe | | Retired: dropped by operator decision (2026-12-06) alongside dense DSpark; upstream `qwen38_dense` serves its native 262,144-token context while config-driven YaRN stays available upstream on `qwen38` |
| GDN recovery binds b12x's short-conv kernel getter | | Retired: upstream `8ce927aa`'s `components/gdn_recovery.py` binds the kernel whether b12x exports a JIT function or a getter |
| History drafts on the parallel-draft round | | Retired: upstream `1bd120f8` (#94) and core `c146d7be6` (#620) removed history drafts and copy buffers; fork removed `--history-drafts` from its qualification drivers in `acf461d8` |
| `qwen3.8-flash-yarn4` and rope-scaled Flash Next rotary tables | | Retired: upstream `8ba8b287` takes the Flash Next YaRN from the checkpoint's configuration with the attention factor; a checkpoint directory carrying the model card's YaRN block replaces the alias |
| Image input for the dense Qwen recipe | | Retired: upstream `32009ad1` prepares the dense vision encoder |
| FP8 paged prefill kernel call passes `kv_tile_ranges` | | Retired: upstream `ce095402` passes the argument |
| Qwen preparation accepts the locked Transformers release | | Retired: upstream `069f7189` requires the locked release |

Qualification on this base: in the preparation image built for `v0.7.10-r1` (CPU-only, `--locked`),
`pytest tests -q` adds zero failing test IDs over upstream recipes `92d9f7f3f` installed against
core `706fdae0f` (`v0.7.10`, one commit past the tag) and FlashInfer `c0f8a318`.
Muse Glimmer 1.5 (`muse_glimmer`, 1M context, BF16 KV, DFlash2 via local `--draft-model`, vision,
concurrency 16, 103 graphs, 5,615,616 KV tokens on RTX PRO 6000, `gb202-tp1-202612221008`) has
been exported and served live on `v0.7.8-r1`; Elephant-1 and Qwen3.8 have not yet been exported
or served on `v0.7.10-r1`.
The GPU tests, exports and measurements that have not run on this base are listed in
[docs/TODO.txt](docs/TODO.txt).

---

> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

# Hyperflare Recipes

Official model recipes, reusable PyTorch and b12x/Triton model components, and
qualification drivers for preparing runtime cores served by
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (Flare / Helios).

## Design principles

- **Embrace PyTorch and FlashInfer/b12x at build time; serve from Rust.**
  Recipes load checkpoints, autotune b12x operators, compile complete forwards,
  and capture CUDA graphs into a runtime core exported by `ignition` and
  `flare_heliopause`. Helios in `NVIDIA/hyperflare-inference` serves that core
  without Python.
- **Build on the model ecosystem.** Reuse canonical Transformers forwards where
  their dataflow fits, and replace only the smallest coherent modules needed for
  layout, state, or execution control.
- **Share reusable execution mechanisms without a rigid framework.** Keep
  model-specific composition in `hyperflare_recipes/recipes/` and reusable
  projections, MoE, attention, MLA, GDN, Mamba, head exchange, offload, and
  speculation blocks in `hyperflare_recipes/components/`.
- **Keep core Flare small and recipe-free.** Core `ignition` in
  `NVIDIA/hyperflare-inference` owns preparation orchestration, planning,
  export, and the 14 Helios-ABI component interfaces; Helios owns scheduling,
  cache storage, and request handling.

## Repository layout

- `hyperflare_recipes/recipes/` — 30 official model recipes (`deepseek4`,
  `deepseek41`, `dots_ocr`, `ergo`, `ergo_parallax`, `gemma4`, `glm53`,
  `glm54`, `inkling2` including `inkling2_mini`, `inkling2_parallax`, `kimi3`,
  `kimi31`, `ling33`, `mimo_v2`, `minimax_m3`, `mistral5`, `muse_glimmer`,
  `muse_spark`, `nemotron_h`, `nemotron_parse`, `ovis_ocr3`, `qwen38` including
  `qwen4_35b`, `qwen38_dense` including `qwen35_dense`, `qwen35_9b`, and
  `qwen35_08b`, `step5`, `voxtral`).
- `hyperflare_recipes/components/` — reusable b12x, Triton, and CUDA model
  building blocks.
- `hyperflare_recipes/parameters.py`, `hyperflare_recipes/cli.py` — shared
  recipe parameter groups and the `ignition` CLI entrypoint wrapping
  `ignition.cli.main(...)` from `NVIDIA/hyperflare-inference`.
- `hyperflare_recipes/fixtures/`, `hyperflare_recipes/reference/` —
  operator-tuning benchmark fixtures and numerical reference implementations.
- `qualify/`, `tests/`, `scripts/`, `tools/` — model qualification drivers,
  benchmarks, and recipe test suites.
- `docs/` — [model preparation and catalog](docs/model-preparation.md),
  per-family notes in `docs/models/`,
  [recipe development](docs/model-development.md), and
  [commit design review](docs/design-review.md). Shared engine, CLI, runtime,
  and performance documentation lives in
  [`NVIDIA/hyperflare-inference/docs/`](https://github.com/NVIDIA/hyperflare-inference/tree/main/docs).

## Usage

Install dependencies (including `ignition[prepare]` and `flare-heliopause` from
`NVIDIA/hyperflare-inference`) and export a model core:

```sh
uv sync --extra test
.venv/bin/ignition export MODEL --gpus 0
```

Serve the exported core with the native `flare` executable from
`NVIDIA/hyperflare-inference`:

```sh
flare run CORE
```

All core preparation and publishing subcommands (`export`, `debug-serve`,
`bench`, `join`, `convert`, `edit`, `keygen`, `key-password`, `sign`,
`relocate-weights`) are provided by `ignition.cli` and inherited automatically.
See [model preparation and catalog](docs/model-preparation.md) for environment
setup and the official recipe table.

## Building an independent recipe repository

External recipe repositories do not need to merge into Flare or
`hyperflare-recipes`. Depend on `ignition` from `NVIDIA/hyperflare-inference`
(and optionally `hyperflare-recipes` to reuse b12x model components) and expose
a CLI entrypoint calling `ignition.cli.main`:

```python
from pathlib import Path
from ignition.cli import main as ignition_main
from .recipes import RECIPES

def main(argv=None) -> int:
    return ignition_main(
        argv,
        recipes=RECIPES,
        prog="my-recipes",
        source_roots=(("my_recipes", Path(__file__).resolve().parent),),
    )
```

## Licensing and contributions

Project code is licensed under [Apache 2.0](LICENSE). Contributions require the
Developer Certificate of Origin sign-off described in
[CONTRIBUTING.md](CONTRIBUTING.md) and commit design review in
[docs/design-review.md](docs/design-review.md). Third-party attributions are
listed in [NOTICE](NOTICE); upstream terms remain applicable to third-party code
and assets.

The DeepSeek recipe assets retain their
[MIT license](hyperflare_recipes/recipes/deepseek41/assets/LICENSE). Upstream
chat templates are fetched with the model checkpoints and annotated locally
using bundled insertion patches. Gemma uses pinned Google sources, and Kimi K3 /
K3.1 segmented renderers are included as project code. See
[sampling and frontend assets](docs/model-development.md#sampling-and-frontend-assets).
