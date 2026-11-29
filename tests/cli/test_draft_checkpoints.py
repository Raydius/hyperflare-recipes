# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""External draft models share the configured target-checkpoint hub cache."""

from dataclasses import replace
from importlib import import_module
import sys
from types import SimpleNamespace

import pytest

from ignition import planning
from ignition.cli.config import Configuration
from ignition.cli.preparation import Host, derive
from hyperflare_recipes.recipes import ResolvedModel, recipes


@pytest.mark.parametrize(
    "name,embedded",
    [("nemotron_h", False), ("kimi3", False), ("kimi3", True), ("muse_spark", False),
     ("muse_glimmer", False), ("muse_glimmer", True), ("qwen38_dense", False)],
)
@pytest.mark.parametrize("custom_cache", [False, True])
@pytest.mark.parametrize("drafting", [False, True])
def test_draft_preparation_selects_local_or_hub_snapshot(monkeypatch, tmp_path, name, custom_cache, drafting, embedded):
    import huggingface_hub

    monkeypatch.setenv("HOME", str(tmp_path))
    values = {"paths": {"hub_cache": str(tmp_path / "custom-hub")}} if custom_cache else {}
    configuration = Configuration(tmp_path / "config.toml", values, exists=True)
    hub_cache = configuration.directory("hub_cache")
    recipe = next(recipe for recipe in recipes() if recipe.name == name)
    model = ResolvedModel(recipe, recipe.checkpoints[0])
    world = recipe.tensor_parallel[0]
    gpus = tuple(planning.Gpu(i, "Blackwell", f"GPU-{i}", 256 << 30, 250 << 30, (12, 0))
                 for i in range(world))
    params = replace(recipe.parameters, max_concurrency=4, speculation=recipe.speculation if drafting else None)
    plan = derive(configuration, model, Host(gpus, None), gpus=f"0-{world - 1}", parameters=params)
    assert plan.hub_cache == hub_cache

    draft = import_module(f"hyperflare_recipes.recipes.{name}." + ("config" if name == "kimi3" else "draft_config"))
    repository = draft.DSPARK_REPOSITORY if name == "kimi3" else draft.REPOSITORY
    revision = draft.DSPARK_REVISION if name == "kimi3" else draft.REVISION
    snapshot = hub_cache / f"models--{repository.replace('/', '--')}" / "snapshots" / revision
    if drafting:
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}")
        (snapshot / "model.safetensors").touch()

    # Use the real hub reader offline: it must find this exact cached revision,
    # even when the library was imported before Flare's cache configuration.
    download = huggingface_hub.snapshot_download
    downloads = []

    def cached_download(repository, **options):
        downloads.append(repository)
        assert options["allow_patterns"] == ("config.json", "model.safetensors")
        return download(repository, **options, local_files_only=True)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", cached_download)

    def prepare_model(snapshot, config, **options):
        return config

    def preparation_config(**options):
        return SimpleNamespace(**(dict(draft_checkpoint=None) | options))

    monkeypatch.setitem(sys.modules, f"hyperflare_recipes.recipes.{name}.bootstrap", SimpleNamespace(
        PreparationConfig=preparation_config, prepare=prepare_model, prepare_rank=prepare_model))
    monkeypatch.setitem(sys.modules, "ignition.preparation.rank_group", SimpleNamespace(
        prepare_group=lambda snapshot, config, prepare, **options: config))
    target = tmp_path / "target"
    if embedded:
        subdir = "assistant" if name == "muse_glimmer" else "dspark"
        snapshot = target / subdir
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}")
        (snapshot / "model.safetensors").touch()
    config = recipe.prepare(target, plan, compile_forwards=True, kernel_cache=None, progress=None)
    assert (config.parameters.speculation is not None) is drafting
    if name in ("muse_spark", "muse_glimmer", "qwen38_dense"):
        assert getattr(config, "draft_snapshot", None) == (snapshot if drafting else None)
        if name == "muse_glimmer":
            assert getattr(config, "draft_is_embedded", False) is (drafting and embedded)
        if drafting:
            spec = config.parameters.speculation
            assert spec.widths == plan.speculation.widths
            assert spec.fixed_width == plan.speculation.fixed_width
            assert spec.effective_token_capacity(config.parameters.max_concurrency) == (
                128 if name == "qwen38_dense" else 64 if name == "muse_glimmer" else 32
            )
            assert spec.graph_budget == (16 if name == "muse_glimmer" else 64)
    else:
        assert config.draft_checkpoint == (str(snapshot) if drafting else None)
    assert downloads == ([repository] if drafting and not embedded else [])


@pytest.mark.parametrize("custom_cache", [False, True])
@pytest.mark.parametrize("method", [None, "dspark", "dflash2"])
def test_inkling2_mini_dflash2_uses_configured_hub_cache(monkeypatch, tmp_path, custom_cache, method):
    import huggingface_hub
    from hyperflare_recipes.recipes.inkling2 import dflash

    monkeypatch.setenv("HOME", str(tmp_path))
    values = {"paths": {"hub_cache": str(tmp_path / "custom-hub")}} if custom_cache else {}
    configuration = Configuration(tmp_path / "config.toml", values, exists=True)
    hub_cache = configuration.directory("hub_cache")
    recipe = next(r for r in recipes() if r.name == "inkling2_mini")
    model = ResolvedModel(recipe, recipe.checkpoints[0])
    gpus = (planning.Gpu(0, "Blackwell", "GPU-0", 256 << 30, 250 << 30, (12, 0)),)
    speculation = None if method is None else replace(recipe.speculation, method=method)
    params = replace(recipe.parameters, max_concurrency=4, speculation=speculation)
    plan = derive(configuration, model, Host(gpus, None), gpus="0", parameters=params)
    assert plan.hub_cache == hub_cache

    snapshot = hub_cache / f"models--{dflash.REPOSITORY.replace('/', '--')}" / "snapshots" / dflash.REVISION
    if method == "dflash2":
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}")
        (snapshot / "model.safetensors").touch()

    download = huggingface_hub.snapshot_download
    downloads = []

    def cached_download(repository, **options):
        downloads.append(repository)
        assert options["allow_patterns"] == ("config.json", "model.safetensors")
        return download(repository, **options, local_files_only=True)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", cached_download)
    monkeypatch.setitem(sys.modules, "hyperflare_recipes.recipes.inkling2.bootstrap", SimpleNamespace(
        PreparationConfig=lambda **options: SimpleNamespace(**options),
        prepare_rank=lambda snapshot, config, **options: config,
    ))
    config = recipe.prepare(tmp_path / "target", plan, compile_forwards=True, kernel_cache=None, progress=None)
    assert config.draft_snapshot == (snapshot if method == "dflash2" else None)
    assert downloads == ([dflash.REPOSITORY] if method == "dflash2" else [])


def test_resolve_draft_snapshot_skips_incomplete_indexed_peer_copy(tmp_path):
    import json
    import shutil

    import torch
    from safetensors.torch import save_file

    from hyperflare_recipes.components.draft_snapshot import resolve_draft_snapshot
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "config.json").write_text("{}")
    weights = {"embed": "model.safetensors", "head": "model-head.safetensors"}
    (shared / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))
    save_file({"embed": torch.ones(1)}, shared / weights["embed"])
    peer = shutil.copytree(shared, tmp_path / "peer")
    save_file({"head": torch.ones(1)}, shared / weights["head"])

    selected = resolve_draft_snapshot(
        shared, repository="org/draft", revision="rev1", rank=1, hosts=("primary", "peer"),
        allow_sharded=True, local_subdir=peer, expect_local_subdir=True,
    )
    assert set(inspect_indexed_checkpoint(selected).tensors) == {"embed", "head"}


GPU = planning.Gpu(0, "Blackwell", "GPU-0", 256 << 30, 250 << 30, (12, 0))


def _draft_folder(tmp_path, *names):
    folder = tmp_path / "draft"
    folder.mkdir()
    for name in names:
        (folder / name).write_bytes(b"{}")
    return folder


def _planner(tmp_path, name, alias=None):
    """Plan `name`'s checkpoint with a proposal method, an optional draft folder, and other parameter changes."""
    recipe = next(recipe for recipe in recipes() if recipe.name == name)
    checkpoint = next(checkpoint for checkpoint in recipe.checkpoints if alias in (None, checkpoint.alias))
    configuration = Configuration(tmp_path / "config.toml", {}, exists=True)

    def plan(method=None, folder=None, *, speculation=True, drafts=None, **changes):
        params = recipe.parameters
        if method is not None:
            params = replace(params, speculation=replace(params.speculation, method=method))
        if drafts is not None:
            params = replace(params, speculation=replace(params.speculation, draft_tokens=drafts))
        if folder is not None:
            params = replace(params, draft_model=replace(params.draft_model, folder=folder))
        params = replace(params, **changes)
        if not speculation:
            params = params.without_speculation()
        return derive(configuration, ResolvedModel(recipe, checkpoint), Host((GPU,), None), gpus="0", parameters=params)

    return recipe, plan


def _stub_bootstrap(monkeypatch, name, *entry_points):
    prepare = lambda snapshot, config, **options: config
    monkeypatch.setitem(sys.modules, f"hyperflare_recipes.recipes.{name}.bootstrap", SimpleNamespace(
        PreparationConfig=lambda **options: SimpleNamespace(**options), **dict.fromkeys(entry_points, prepare)))


def _record_downloads(monkeypatch, pinned):
    import huggingface_hub

    downloads = []

    def download(repository, **options):
        downloads.append((repository, options["revision"], options["allow_patterns"]))
        return str(pinned)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    return downloads


def test_qwen38_dflash2_loads_a_draft_folder_or_the_pinned_download(monkeypatch, tmp_path):
    """qwen38 reads `--draft-model` only for DFlash2 proposals; its MTP module is part of the target."""
    from ignition.errors import UsageError
    from hyperflare_recipes.recipes.qwen38 import draft_config

    monkeypatch.setenv("HOME", str(tmp_path))
    folder = _draft_folder(tmp_path, "config.json", "model.safetensors")
    recipe, plan = _planner(tmp_path, "qwen38")
    downloads = _record_downloads(monkeypatch, tmp_path / "pinned")
    _stub_bootstrap(monkeypatch, "qwen38", "prepare_model", "prepare_rank")

    def prepared(plan):
        return recipe.prepare(tmp_path / "target", plan, compile_forwards=True, kernel_cache=None, progress=None)

    assert prepared(plan("dflash2", folder)).draft_snapshot == folder and not downloads
    assert prepared(plan("dflash2")).draft_snapshot == tmp_path / "pinned"
    assert downloads == [(draft_config.REPOSITORY, draft_config.REVISION, ("config.json", "model.safetensors"))]
    with pytest.raises(UsageError, match="qwen3.8-flash loads no external draft with --speculative-method mtp"):
        plan("mtp", folder)
    with pytest.raises(UsageError, match="--draft-model requires speculation"):
        plan("dflash2", folder, speculation=False)
    with pytest.raises(UsageError, match="--draft-model applies to single-host export"):
        plan("dflash2", folder, multi_host=True)
    (folder / "model.safetensors").unlink()
    with pytest.raises(UsageError, match="lacks model.safetensors"):
        plan("dflash2", folder)


def test_a_draft_folder_is_recorded_by_name_without_its_host_path(tmp_path):
    from ignition.parameters import ParameterContext

    folder = _draft_folder(tmp_path, "config.json", "model.safetensors")
    recipe, plan = _planner(tmp_path, "qwen38")
    prepared = plan("dflash2", folder)
    context = ParameterContext(recipe=recipe, checkpoint=prepared.checkpoint, root=prepared.parameters,
                               defaults=recipe.parameters)
    arguments = prepared.parameters.reproduction_args(context)
    assert arguments[arguments.index("--draft-model") + 1] == "draft"
    assert not any(str(tmp_path) in argument for argument in arguments)
    assert prepared.parameters.to_dict()["draft_model"] == "draft"
    assert plan("dflash2").parameters.to_dict()["draft_model"] is None


def test_a_checkpoint_directory_with_recipe_parses_and_lists_the_draft_folder(monkeypatch, tmp_path, capsys):
    """`--recipe` selects the recipe whose parameters a directory's parser and help carry."""
    import json
    from pathlib import Path

    from ignition.cli import parse_args
    from ignition.errors import UsageError
    from hyperflare_recipes.recipes.qwen38.checkpoint_schema import ARCHITECTURE

    directory = tmp_path / "flash"
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps({"architectures": [ARCHITECTURE], "text_config": {}}))
    (tmp_path / "config.toml").write_text("")
    monkeypatch.chdir(tmp_path)
    tokens = ["export", str(directory), "--recipe", "qwen38", "--config", "config.toml"]
    args = parse_args([*tokens, "--draft-model", "draft", "--force-moe-decode-a16"], recipes=recipes())
    assert args.recipe_name == "qwen38" and args.draft_model == Path("draft") and args.force_moe_decode_a16 is True
    with pytest.raises(SystemExit):
        parse_args([*tokens, "--help"], recipes=recipes())
    listed = capsys.readouterr().out
    assert "--draft-model" in listed and "--force-moe-decode-a16" in listed
    with pytest.raises(UsageError, match="--draft-model is not supported by gemma-4-e2b"):
        parse_args(["export", "gemma-4-e2b", "--draft-model", "draft", "--config", "config.toml"], recipes=recipes())


def _dense_qwen(tmp_path, alias="daisyrose-27b"):
    return _planner(tmp_path, "qwen38_dense", alias)


def test_dense_qwen_loads_the_draft_its_method_pins_or_a_dspark_draft_folder(monkeypatch, tmp_path):
    """DSpark reads `--draft-model` or its pinned download; DFlash2 downloads its own pin and accepts no folder."""
    from ignition.errors import UsageError
    from hyperflare_recipes.recipes.qwen38_dense import draft_config, dspark_config

    monkeypatch.setenv("HOME", str(tmp_path))
    folder = _draft_folder(tmp_path, "config.json", "model.safetensors")
    recipe, plan = _dense_qwen(tmp_path)
    pinned = tmp_path / "pinned"
    downloads = _record_downloads(monkeypatch, pinned)
    _stub_bootstrap(monkeypatch, "qwen38_dense", "prepare")

    def prepared(plan):
        return recipe.prepare(tmp_path / "target", plan, compile_forwards=True, kernel_cache=None, progress=None)

    files = ("config.json", "model.safetensors")
    from_folder = prepared(plan("dspark", folder))
    assert from_folder.draft_snapshot == folder and not downloads
    assert from_folder.parameters.speculation.method == "dspark"
    assert prepared(plan("dspark")).draft_snapshot == pinned
    assert downloads == [(dspark_config.REPOSITORY, dspark_config.REVISION, files)]
    default = prepared(plan("dflash2"))
    assert default.draft_snapshot == pinned and default.parameters.speculation.method == "dflash2"
    assert downloads[1] == (draft_config.REPOSITORY, draft_config.REVISION, files)
    with pytest.raises(UsageError, match="daisyrose-27b loads no external draft with --speculative-method dflash2"):
        plan("dflash2", folder)
    (folder / "model.safetensors").unlink()
    with pytest.raises(UsageError, match="lacks model.safetensors"):
        plan("dspark", folder)


def test_dense_qwen_dspark_costs_and_refusals(tmp_path):
    from ignition.errors import UsageError

    recipe, plan = _dense_qwen(tmp_path)
    dspark, dflash = plan("dspark"), plan("dflash2")
    # The plans hold four image slots, whose rotary offset makes each continuation row 256 bytes larger.
    assert (dspark.costs.state_row_bytes, dspark.costs.page_bytes) == (166_341_120, 5_505_024)
    assert (dflash.costs.state_row_bytes, dflash.costs.page_bytes) == (193_866_240, 4_194_304)
    assert dspark.costs.graph_bytes == dflash.costs.graph_bytes
    assert dflash.weights_bytes - dspark.weights_bytes == 3_953_666_560 - 3_714_705_920
    assert recipe.speculative_methods["dspark"].label == "DSpark"
    head = replace(recipe.parameters.draft_quantization, draft_head_quantization="mxfp8")
    # DSpark proposes at most seven tokens and reads the target's vocabulary head; DFlash2 takes both settings.
    with pytest.raises(UsageError, match="--mtp-draft-tokens must be 0 through 7 with --speculative-method dspark"):
        plan("dspark", drafts=8)
    with pytest.raises(UsageError, match="--draft-head-quantization: the DSpark draft uses the target's vocabulary head"):
        plan("dspark", draft_quantization=head)
    assert plan("dspark", drafts=7).parameters.speculation.draft_tokens == 7
    assert plan("dflash2", drafts=15).parameters.speculation.draft_tokens == 15
    assert plan("dflash2", draft_quantization=head).parameters.draft_quantization.draft_head_quantization == "mxfp8"


@pytest.mark.parametrize("name, method", [("qwen38", "dflash2"), ("muse_glimmer_nvfp4", None)])
def test_the_rebuild_manifest_records_a_draft_folder_by_name(tmp_path, name, method):
    """The export writes this manifest into the core; it holds plain values and no host-local path."""
    from ignition.preparation import rebuild_manifest

    folder = _draft_folder(tmp_path, "config.json", "model.safetensors")
    recipe, plan = _planner(tmp_path, name)
    prepared = plan(method, folder)
    manifest = rebuild_manifest.from_plan(ResolvedModel(recipe, prepared.checkpoint), prepared, compiled_forwards=True)
    entries = {entry["key"]: entry for entry in manifest["parameters"]}
    assert entries["draft_model.folder"]["value"] == {"string_value": "draft"}
    assert str(tmp_path) not in str(manifest["parameters"])
    assert "draft_model.folder" not in {
        entry["key"] for entry in rebuild_manifest.from_plan(
            ResolvedModel(recipe, prepared.checkpoint), plan(method), compiled_forwards=True)["parameters"]}


def test_muse_glimmer_loads_a_draft_folder_or_the_pinned_drafter(monkeypatch, tmp_path):
    """Muse Glimmer's drafter declares no method name, so a folder replaces its default draft."""
    from ignition.errors import UsageError
    from hyperflare_recipes.recipes.muse_glimmer_nvfp4 import draft_config

    monkeypatch.setenv("HOME", str(tmp_path))
    folder = _draft_folder(tmp_path, "config.json", "model.safetensors")
    recipe, plan = _planner(tmp_path, "muse_glimmer_nvfp4")
    downloads = _record_downloads(monkeypatch, tmp_path / "pinned")
    _stub_bootstrap(monkeypatch, "muse_glimmer_nvfp4", "prepare")

    def prepared(plan):
        return recipe.prepare(tmp_path / "target", plan, compile_forwards=True, kernel_cache=None, progress=None)

    assert prepared(plan(folder=folder)).draft_snapshot == folder and not downloads
    assert prepared(plan()).draft_snapshot == tmp_path / "pinned"
    assert downloads == [(draft_config.REPOSITORY, draft_config.REVISION, ("config.json", "model.safetensors"))]
    with pytest.raises(UsageError, match="--draft-model requires speculation"):
        plan(folder=folder, speculation=False)
