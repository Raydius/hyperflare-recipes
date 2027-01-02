# Raydius fork: recipe patch notes

This fork carries local recipes and recipe changes on top of
[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes).
It is the recipes half of the Raydius Flare fork; the core half is
[Raydius/flare-local-inference](https://github.com/Raydius/flare-local-inference).

- **Base:** upstream recipes `4e75c2446`, installed with upstream core
  `20239649f` (`v0.8.1` plus fourteen commits). The release is `v0.8.1-r1`. `main`
  mirrors upstream unchanged and `deploy` carries the fork's commits.
- **Core commit:** `pyproject.toml` names `ignition` by the core fork's URL and
  one exact commit, and `uv.lock` records it for `ignition` and
  `flare-heliopause`. A release carries the same tag, `vMAJOR.MINOR.PATCH-rN`,
  in both forks, and this fork's tagged commit locks the core fork's tagged commit.
- **FlashInfer:** upstream `local-inference-lab/flashinfer` `1ee25b642`, locked via
  `branch = "main"` in `pyproject.toml` and recorded by exact SHA in `uv.lock`;
  the fork carries no FlashInfer change.
- **Workflow:** the core fork's
  [FORK.md](https://github.com/Raydius/flare-local-inference/blob/deploy/FORK.md)
  specifies the branch model, the mirror sync, and the move to a newer upstream
  for both forks. Its
  [README](https://github.com/Raydius/flare-local-inference/blob/deploy/README.md)
  holds the full patch notes, including the core-side patches.
- **Open checks:** [docs/TODO.txt](docs/TODO.txt).

## Patches in this repository

Each verdict is judged against upstream recipes `4e75c2446` installed with core
`20239649f` (`v0.8.1` plus fourteen commits). "Kept" and "adapted" patches are absent from upstream;
an adapted patch was also fitted to an upstream mechanism on this base.

| Patch | Paths | Verdict |
|---|---|---|
| Elephant-1 recipe `elephant1` (alias `elephant-1-9b`) | `hyperflare_recipes/recipes/elephant1/`, `hyperflare_recipes/components/weights.py`, `gated_delta.py`, `hyperflare_recipes/recipes/qwen38_dense/decoder.py` | Adapted (to upstream `#828` NVFP4 KV cache): explicit `kv_cache_dtype = "bf16"`, `gdn_key_heads`, `gdn_value_heads`, and `gdn_value_dim` on `elephant1/config.py`, and strict `kv_cache_dtype == "fp8"` query-dtype selection in `qwen38_dense/decoder.py`; upstream `4e75c2446` has no `elephant1` and no `elephant-1-9b` alias |
| Elephant-1 trained block mask, prepared side | `hyperflare_recipes/recipes/elephant1/attention.py`, `contract.py`, `hyperflare_recipes/components/varlen_attention.py` | Adapted (re-export required for pre-`v0.8.0-r1` cores): core `#1140`, `#1336`, `#1525`, and `#1318` claimed `FrontendContract` fields 11–14 for `speech`, `reasoning_effort`, `encode`, and `transcription`, keeping `block_end_marker` on field 100; Elephant-1 packages exported before `v0.8.0-r1` (field 11, 12, or 13) are refused at load and need a new export |
| `--draft-model` folder for `qwen38` and `muse_glimmer` | `hyperflare_recipes/parameters.py` (`DraftModelParameters`), `hyperflare_recipes/recipes/qwen38/{recipe,decoder_state}.py`, `hyperflare_recipes/recipes/muse_glimmer/recipe.py` | Kept: upstream `4e75c2446` declares no `DraftModelParameters` and no `--draft-model` flag |
| BF16 KV cache default and `--online-mxfp8` rebuild/manifest guards for `muse_glimmer` | `hyperflare_recipes/recipes/muse_glimmer/recipe.py`, `tests/recipes/{test_muse_glimmer,test_muse_glimmer_fp8_head}.py`, `docs/models/gemma4-and-muse.md` | Adapted: upstream `4e75c2446` merged both QAD checkpoint layouts (`#785`, `#804`) but still defaults `muse_glimmer` to `fp8` KV and lacks the `--online-mxfp8` rebuild exemption (records without `bf16_lm_head`) and `--reuse-weights` manifest invariance (omitting disabled `online_mxfp8*` keys). RTX PRO 6000 export/serving passed on `v0.8.1-r1` (`gb202-tp1-202701020856`) |
| YaRN-scaled `qwen38` contexts with DFlash2 (`> 262,144` up to `1,048,576`) | `hyperflare_recipes/recipes/qwen38/recipe.py`, `hyperflare_recipes/recipes/qwen38/bootstrap.py`, `docs/models/qwen38.md` | Kept: upstream `4e75c2446` still calls `draft_config.validate_context(config.context)` in `recipes/qwen38/bootstrap.py`, whereas this fork removes the `qwen38` check while keeping `DFlash2Config.validate_context` intact |
| Elephant-1 and DFlash2 qualification tools | `qualify/elephant1_*.py`, `qualify/dflash2_*.py`, `qualify/long_context_passkey.py` | Kept: upstream `4e75c2446` carries none of these tools |
| MXFP8 and BF16 `muse_glimmer` checkpoints with calibrated FP8 KV scales, and `--online-mxfp8` ([PR #785](https://github.com/local-inference-lab/hyperflare-recipes/pull/785)) | | Retired (2027-01-01): merged upstream in `4b70b86e0` (`#785`), an ancestor of `4e75c2446`; fork backport `caba3c3ad` dropped during rebase |
| NVFP4 embeddings and a per-tensor FP8 `lm_head` for `muse_glimmer` ([PR #804](https://github.com/local-inference-lab/hyperflare-recipes/pull/804)) | | Retired (2027-01-01): superseded by upstream `686228aa0` and `888d5eebe` (`#804`, supporting TP=1 and TP=2), ancestors of `4e75c2446`; fork commit `bf7ead229` dropped during rebase while keeping the `--online-mxfp8` rebuild/manifest guards above |
| Schema-v2 runtime steering sidecar (`--steering-sidecar`) for `muse_glimmer` (upstream [PR #689](https://github.com/local-inference-lab/hyperflare-recipes/pull/689), `2c2ef761df2530d0c4410e8523d28cf5924d3c30`) | | Retired (2026-12-28): merged upstream in `2c2ef761d` (merge `1558ad680`), an ancestor of `2bbdfb347`; fork backport commit `44368e548` dropped during rebase |
| 1M native context default for `muse_glimmer` ([PR #654](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/654)) | | Retired (2026-12-28): merged upstream in `c3e898fbc`, an ancestor of `2bbdfb347`; fork keeps only its `bf16` KV cache default and `DraftModelParameters` |
| Muse Glimmer 1.5 recipe `muse_glimmer_1_5_nvfp4` (and `muse_glimmer_nvfp4`) | | Retired (2026-12-21): dropped by operator decision during the move to upstream recipes `00a856af7`, superseded by upstream `6c3acae02` (#588), which adds the official `muse_glimmer` recipe (`muse-glimmer-1.5-30b-nvfp4`) using stock Helios `PATCH_MERGE_IMAGE_PREPARATION` and `BRACKETED_IMAGE_LAYOUT`. Core `WindowedPatch` load support was subsequently retired on 2027-01-01 so upstream `#1648` `SlicedCanvas` keeps wire numbers `13`/`12`/`13` |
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

Qualification on this base: in the preparation image built for `v0.8.1-r1` (`local/flare-ignition:0.8.1-r1`,
CPU-only, `--locked`, core `68338784c`, recipes `286e55c6d`, FlashInfer `1ee25b642`), `pytest tests -q`
(`11,057` passed, `28` failed, `7,179` skipped; `0` `NOT RUN`) adds zero failing test IDs over unmodified
upstream recipes `4e75c2446` installed against core `20239649f` (`v0.8.1` plus fourteen commits) and
FlashInfer `1ee25b642`.
On RTX PRO 6000 (SM120, 96 GB), `local/flare-ignition:0.8.1-r1` loaded the `0.8.0-r2`-exported Muse Glimmer
1.5 QAD package (`gb202-tp1-202612302036`, 5.6 s startup) and exported and served its own QAD package
(`gb202-tp1-202701020856`, ~38 min, 24.5 GiB model memory, 5,410,816 KV tokens), passing `/v1/models`
parity, text, streaming, 3-turn chat, image, tool calls (`auto` and `required`), strict JSON schema,
8 concurrent requests, engine DUO steering (`0.0` stock match, `1.0` coherent shift), and router
`x-flare-steering` (`on`, `off`, absent, `auto` switching only on refusal with zero `fail_open`).
On the same image and GPU, a NemoChonk Nano 95B (`mistral5`) package (`gb202-tp1-202701021005`,
`--moe-w2-compact auto`, `--autotune-effort default`) exported and passed text, image, 3-turn chat,
192K-token lookup, 26 tool-call requests (0 invalid), streaming, strict JSON schema, 8 concurrent requests,
and router checks (~298 tok/s at 1 request and ~2,175 tok/s at 16 requests at 475 W).
Elephant-1 (re-export required for `block_end_marker` field 100), Qwen profiles, multi-GPU, RTX 5060 Ti,
and CUDA/TP pytest suites have not been tested on `v0.8.1-r1`.
The GPU tests, exports and measurements that have not run on this base are listed in
[docs/TODO.txt](docs/TODO.txt) and the core fork's `docs/TODO.md`.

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
