# Raydius fork: recipe patch notes

This fork carries local recipes and recipe changes on top of
[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes).
It is the recipes half of the Raydius Flare fork; the core half is
[Raydius/flare-local-inference](https://github.com/Raydius/flare-local-inference).

- **Base:** upstream recipes `72498d4a`, installed with upstream core
  `9375d679`, which is 12 commits past core's `v0.4.1` tag; upstream has no
  later tag. The release is `v0.4.1-r1`. `main` mirrors upstream unchanged and `deploy` carries the fork's
  commits.
- **Core commit:** `pyproject.toml` names `ignition` by the core fork's URL and
  one exact commit, and `uv.lock` records it for `ignition` and
  `flare-heliopause`. A release carries the same tag, `vMAJOR.MINOR.PATCH-rN`,
  in both forks, and this fork's tagged commit locks the core fork's tagged commit.
- **FlashInfer:** `Raydius/flashinfer` `cfc2c0d7`, which is
  `local-inference-lab/flashinfer` `274eb290`, the revision upstream names for the core
  base `e85019b9`, plus one commit (branch `rebase-20261130-evict`).
- **Workflow:** the core fork's
  [FORK.md](https://github.com/Raydius/flare-local-inference/blob/deploy/FORK.md)
  specifies the branch model, the mirror sync, and the move to a newer upstream
  for both forks. Its
  [README](https://github.com/Raydius/flare-local-inference/blob/deploy/README.md)
  holds the full patch notes, including the core-side patches.
- **Open checks:** [docs/TODO.txt](docs/TODO.txt).

## Patches in this repository

Each verdict is judged against upstream recipes `72498d4a` installed with core
`9375d679`. "Kept" and "adapted" patches are absent from upstream;
an adapted patch was also fitted to an upstream mechanism on this base.

| Patch | Paths | Verdict |
|---|---|---|
| Muse Glimmer recipe `muse_glimmer_nvfp4` (alias `muse-glimmer-30b-nvfp4`) | `hyperflare_recipes/recipes/muse_glimmer_nvfp4/`, `hyperflare_recipes/reference/muse_glimmer.py` | Adapted: declares `MuseGlimmerParameters` on upstream's recipe parameters (#54) and composes the shared `--draft-model` group |
| Elephant-1 recipe `elephant1` (alias `elephant-1-9b`) | `hyperflare_recipes/recipes/elephant1/`, `hyperflare_recipes/components/weights.py`, `gated_delta.py` | Adapted: declares `Elephant1Parameters` on upstream's recipe parameters and passes native dense activations to its tuning session |
| Elephant-1 trained block mask, prepared side | `hyperflare_recipes/recipes/elephant1/attention.py`, `contract.py` | Kept |
| DSpark drafting and DaisyRose-27B in the dense Qwen recipe (`--speculative-method dspark`, alias `daisyrose-27b`) | `hyperflare_recipes/recipes/qwen38_dense/`, `hyperflare_recipes/components/dflash2_weights.py` | Adapted: the limits of 7 draft tokens and no draft-head or draft-body quantization are checked in `Qwen38DenseParameters.validate`, and the method declares its label `DSpark` |
| YaRN context for the dense Qwen recipe | `hyperflare_recipes/recipes/qwen38_dense/` | Adapted: takes YaRN from the checkpoint's `text_config.rope_parameters` through the `qwen38` checkpoint inspection, with the Transformers tables and attention factor, as upstream's `8ba8b287` does for `qwen38`; the frequency-only mechanism and the `daisyrose-27b-yarn4` alias are retired |
| `--draft-model` folder for `qwen38`, `qwen38_dense` and Muse Glimmer | `hyperflare_recipes/parameters.py` (`DraftModelParameters`), `hyperflare_recipes/recipes/qwen38/recipe.py` | Adapted: a recipe parameter group that the three recipes compose; the rebuild record holds the folder's name |
| History drafts on the parallel-draft round | `hyperflare_recipes/components/parallel_draft.py`, `packed_speculation.py` | Adapted: upstream's shared round (`d08bc538`) substitutes the copies; the fork binds copy buffers for the MiMo V2.6 Pro and Nemotron Bolt rounds |
| Elephant-1 and DFlash2 qualification tools | `qualify/elephant1_*.py`, `qualify/dflash2_*.py`, `qualify/long_context_passkey.py` | Kept |
| `qwen3.8-flash-yarn4` and rope-scaled Flash Next rotary tables | | Retired: upstream `8ba8b287` takes the Flash Next YaRN from the checkpoint's configuration with the attention factor; a checkpoint directory carrying the model card's YaRN block replaces the alias |
| Image input for the dense Qwen recipe | | Retired: upstream `32009ad1` prepares the dense vision encoder |
| FP8 paged prefill kernel call passes `kv_tile_ranges` | | Retired: upstream `ce095402` passes the argument |
| Qwen preparation accepts the locked Transformers release | | Retired: upstream `069f7189` requires the locked release |

Qualification on this base: the CPU suite (`pytest tests -q`) fails no test
that it passes on upstream `72498d4a`, apart from modules that need test
helpers only the core repository holds. Three cores were exported through the
console from the `v0.4.1-r1` preparation image and served on one RTX PRO 6000
(`qualify/results/v0.4.1-r1/`): Flash Next from a YaRN checkpoint directory
with the DFlash2 draft and A16 decode at 8 sequences, which also retrieved a
passkey at 200,000 and 1,000,000 tokens; Muse Glimmer with its DFlash2 drafter
at 16 sequences; and Elephant-1 at concurrency 4. Each answered its served
checks, and each core's recorded preparation parameters hold every setting its
profile fills. The GPU tests, the DSpark and dense YaRN exports and the
measurements that have not run on this base are listed in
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
