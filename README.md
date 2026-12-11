# Raydius fork: recipe patch notes

This fork carries local recipes and recipe changes on top of
[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes).
It is the recipes half of the Raydius Flare fork; the core half is
[Raydius/flare-local-inference](https://github.com/Raydius/flare-local-inference).

- **Base:** upstream recipes `8ce927aa`, installed with upstream core
  `86018cf1`, one commit past core's `v0.7.3` tag. The release is `v0.7.3-r1`. `main`
  mirrors upstream unchanged and `deploy` carries the fork's commits.
- **Core commit:** `pyproject.toml` names `ignition` by the core fork's URL and
  one exact commit, and `uv.lock` records it for `ignition` and
  `flare-heliopause`. A release carries the same tag, `vMAJOR.MINOR.PATCH-rN`,
  in both forks, and this fork's tagged commit locks the core fork's tagged commit.
- **FlashInfer:** upstream `local-inference-lab/flashinfer` `de3a55e7`, the
  revision core `86018cf1` pins and both forks lock; the fork carries no FlashInfer change.
- **Workflow:** the core fork's
  [FORK.md](https://github.com/Raydius/flare-local-inference/blob/deploy/FORK.md)
  specifies the branch model, the mirror sync, and the move to a newer upstream
  for both forks. Its
  [README](https://github.com/Raydius/flare-local-inference/blob/deploy/README.md)
  holds the full patch notes, including the core-side patches.
- **Open checks:** [docs/TODO.txt](docs/TODO.txt).

## Patches in this repository

Each verdict is judged against upstream recipes `8ce927aa` installed with core
`86018cf1`. "Kept" and "adapted" patches are absent from upstream;
an adapted patch was also fitted to an upstream mechanism on this base.

| Patch | Paths | Verdict |
|---|---|---|
| Muse Glimmer recipe `muse_glimmer_nvfp4` (alias `muse-glimmer-30b-nvfp4`) | `hyperflare_recipes/recipes/muse_glimmer_nvfp4/`, `hyperflare_recipes/reference/muse_glimmer.py` | Adapted: upstream `8ce927aa` lists no `muse-glimmer-30b-nvfp4` in its recipe names or aliases, and core `0fca99380` limits the image profiles core prepares to upstream's (`ignition/preparation/frontend.py:26-35,60` at core `86018cf1`), so `frontend.py` validates the processor configuration and writes the `muse_glimmer` image settings itself; declares `MuseGlimmerParameters` and composes the shared `--draft-model` group |
| Elephant-1 recipe `elephant1` (alias `elephant-1-9b`) | `hyperflare_recipes/recipes/elephant1/`, `hyperflare_recipes/components/weights.py`, `gated_delta.py` | Adapted: upstream `8ce927aa` has no `elephant1` and no `elephant-1-9b` alias; its Gated DeltaNet component sizes buffers from the head counts a recipe passes (`0708b36c`), and it already runs a quantized projection pair in sequence unless `ParallelProjections.supports` accepts them (`components/gated_delta.py:488-493`, `components/linear.py:739-748` returns false for fp4), so that guard is upstream's and the fork carries only a comment naming why NVFP4 stays out of the parallel join; the recipe declares `Elephant1Parameters` and passes native dense activations to its tuning session |
| Elephant-1 trained block mask, prepared side | `hyperflare_recipes/recipes/elephant1/attention.py`, `contract.py` | Kept |
| `--draft-model` folder for `qwen38` and Muse Glimmer | `hyperflare_recipes/parameters.py` (`DraftModelParameters`), `hyperflare_recipes/recipes/qwen38/recipe.py` | Adapted: upstream `8ce927aa` declares no `--draft-model` group and `qwen38` always downloads the pinned draft (`recipes/qwen38/draft_config.py:8,47`), so `ignition export <qwen38 dir> --draft-model /tmp/d` exits 2 with "unrecognized arguments" there, where the fork's help for the same directory names `--draft-model DIR`; the group takes its method list from the recipe (`parameters.py:803-815`, `recipes/qwen38/recipe.py:115`), the rebuild record holds the folder's name, and a method outside that list is refused (`parameters.py:833`) |
| YaRN-scaled `qwen38` contexts with DFlash2 (`> 262,144` up to `1,048,576`) | `hyperflare_recipes/recipes/qwen38/recipe.py`, `hyperflare_recipes/recipes/qwen38/bootstrap.py`, `docs/models/qwen38.md` | Kept: upstream `ddf4c768` (#164) rejects `qwen38` DFlash2 contexts above the draft checkpoint's declared `max_position_embeddings` (262,144) in planning (`recipe.py`) and preparation (`bootstrap.py`), even though all five DFlash2 draft layers use 2,048-position sliding-window rings and compute rotary angles on the fly from temporal positions; this fork keeps `DFlash2Config.validate_context` intact in `components/dflash2_geometry.py` and removes the three `qwen38` rejections so YaRN 2×/4× checkpoints pair with DFlash2 (empirically verified at 1M context in `qualify/results/yarn4-passkey/dflash2-yarn4.json` and `qualify/results/dflash2-paths-c16/`) |
| Elephant-1 and DFlash2 qualification tools | `qualify/elephant1_*.py`, `qualify/dflash2_*.py`, `qualify/long_context_passkey.py` | Adapted: upstream `8ce927aa` carries none of these tools; removed `--history-drafts` from the DFlash2 and passkey qualification drivers (`acf461d8`), and added `--base-url`, `--lengths`, `--prepend-image`, and `/metrics` isolation to `qualify/dflash2_long_context.py` |
| Steering sidecar for Qwen3.8 (`--steering-sidecar`) | | Retired: dropped during the move to upstream recipes `8ce927aa` (2026-12-09), superseded by upstream `458ff567` (#108), which adds `hyperflare_recipes/components/steering.py` (277 lines), `hyperflare_recipes/recipes/qwen38/steering.py` (94), the `--steering-sidecar` flag (`recipes/qwen38/recipe.py:144`) and `tests/recipes/test_steering_sidecar.py` (1696 lines, 19 tests) for `qwen38` and `deepseek41`, including the row-sharded DMA prefill paths the fork's decoder refused; those three files on `deploy` are upstream's blobs, so the fork keeps no steering code or test, and no steered core has been exported or served |
| DSpark drafting and DaisyRose-27B in the dense Qwen recipe (`--speculative-method dspark`, alias `daisyrose-27b`) | | Retired: dropped by operator decision (2026-12-06) because Qwen3.8-27B dense checkpoint optimizations are no longer pursued; `qwen38_dense` (`bootstrap.py`, `config.py`, `contract.py`, `pool.py`, `recipe.py`, `weights.py`) and shared components (`rotary.py`, `dflash2_weights.py`, `dflash2.py`) equal the upstream `8ce927aa` blobs while `qwen38_dense/decoder.py` keeps the three Elephant-1 hooks |
| YaRN context for the dense Qwen recipe | | Retired: dropped by operator decision (2026-12-06) alongside dense DSpark; upstream `qwen38_dense` serves its native 262,144-token context while config-driven YaRN stays available upstream on `qwen38` |
| GDN recovery binds b12x's short-conv kernel getter | | Retired: upstream `8ce927aa`'s `components/gdn_recovery.py` binds the kernel whether b12x exports a JIT function or a getter |
| History drafts on the parallel-draft round | | Retired: upstream `1bd120f8` (#94) and core `c146d7be6` (#620) removed history drafts and copy buffers; fork removed `--history-drafts` from its qualification drivers in `acf461d8` |
| `qwen3.8-flash-yarn4` and rope-scaled Flash Next rotary tables | | Retired: upstream `8ba8b287` takes the Flash Next YaRN from the checkpoint's configuration with the attention factor; a checkpoint directory carrying the model card's YaRN block replaces the alias |
| Image input for the dense Qwen recipe | | Retired: upstream `32009ad1` prepares the dense vision encoder |
| FP8 paged prefill kernel call passes `kv_tile_ranges` | | Retired: upstream `ce095402` passes the argument |
| Qwen preparation accepts the locked Transformers release | | Retired: upstream `069f7189` requires the locked release |

Qualification on this base: in the preparation image built from this commit pair's code
(CPU-only, `--locked`), the suite `pytest tests -q` adds zero failing test IDs over upstream
recipes `8ce927aa` installed against core `86018cf1` — 16 failed, 5,995 passed, 4,689 skipped,
against the baseline's 16 failed, 5,776 passed, 4,660 skipped — and the collected-ID diff names
only the three `--history-drafts` cases the fork deleted before the move. The checkpoint-backed
and GPU cases skipped: no Muse Glimmer or DFlash2 checkpoint was mounted, and the containers are
CPU-only. On `v0.7.3-r1`, the live 2× YaRN Qwen3.8 DFlash2 core (`Qwen3.6`, `524,288` context,
fixed-width-8 DFlash2, no steering sidecar) was probed under `qualify/results/v0.7.3-r1/qwen-yarn2-live/`:
passkey retrieval passed 15/15 and four-hop variable tracking passed 15/15 (`8k–500k`), sustained
acceptance stayed within criterion (`500k/200k` ratio `0.928`, `320k/200k` ratio `1.216`, all 4
buckets isolated; catalog retrieval passed at `320k`/`200k`/`10k` and missed `service-3752` `owner`
at `500k` under `temperature=1.0, top_k=20`), and multimodal `320k` (`196` image tokens, `319,824`
text tokens) passed visual grounding, retrieval, and isolation (`3.15` accepted/round, `45.9%`
acceptance). Muse Glimmer and Elephant-1 have not been exported or served on `v0.7.3-r1` (earlier
served checks in `qualify/results/v0.4.1-r1/` are from `v0.4.1-r1`), and native-core A/B, SM103,
and TP>1 checks remain open. The GPU tests, exports and measurements that have not run on this base
are listed in [docs/TODO.txt](docs/TODO.txt).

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
