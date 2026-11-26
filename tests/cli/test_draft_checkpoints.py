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


@pytest.mark.parametrize("name,embedded", [("nemotron_h", False), ("kimi3", False), ("kimi3", True), ("muse_spark", False), ("qwen38_dense", False), ("muse_glimmer_nvfp4", False)])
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
        snapshot = target / "dspark"
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}")
        (snapshot / "model.safetensors").touch()
    config = recipe.prepare(target, plan, compile_forwards=True, kernel_cache=None, progress=None)
    assert (config.parameters.speculation is not None) is drafting
    if name in ("muse_spark", "qwen38_dense", "muse_glimmer_nvfp4"):
        assert getattr(config, "draft_snapshot", None) == (snapshot if drafting else None)
        if drafting:
            spec = config.parameters.speculation
            assert spec.widths == plan.speculation.widths
            assert spec.fixed_width == plan.speculation.fixed_width
            assert spec.effective_token_capacity(config.parameters.max_concurrency) == {
                "qwen38_dense": 128, "muse_spark": 32, "muse_glimmer_nvfp4": recipe.speculation.token_capacity}[name]
            assert spec.graph_budget == 64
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


def _dflash_plan(tmp_path, draft_model, *, speculation=True, name="muse_glimmer_nvfp4"):
    configuration = Configuration(tmp_path / "config.toml", {}, exists=True)
    recipe = next(recipe for recipe in recipes() if recipe.name == name)
    gpus = (planning.Gpu(0, "Blackwell", "GPU-0", 256 << 30, 250 << 30, (12, 0)),)
    return recipe, derive(configuration, ResolvedModel(recipe, recipe.checkpoints[0]), Host(gpus, None), gpus="0",
                          concurrency=Setting(4, "test"), speculation=recipe.speculation if speculation else None,
                          draft_model=draft_model)


def _draft_folder(tmp_path, *names):
    folder = tmp_path / "draft"
    folder.mkdir()
    for name in names:
        (folder / name).write_bytes(b"{}")
    return folder


@pytest.mark.parametrize("name,field", [("muse_glimmer_nvfp4", "draft_snapshot")])
def test_a_draft_folder_replaces_the_pinned_download(monkeypatch, tmp_path, name, field):
    import huggingface_hub

    monkeypatch.setenv("HOME", str(tmp_path))
    folder = _draft_folder(tmp_path, "config.json", "model.safetensors")
    recipe, plan = _dflash_plan(tmp_path, folder, name=name)
    assert plan.draft_model == folder

    def download(*args, **options):
        raise AssertionError("a draft folder must not be downloaded")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    prepare = lambda snapshot, config, **options: config
    monkeypatch.setitem(sys.modules, f"hyperflare_recipes.recipes.{name}.bootstrap", SimpleNamespace(
        PreparationConfig=lambda **options: SimpleNamespace(**options), prepare_model=prepare, prepare=prepare))
    config = recipe.prepare(tmp_path / "target", plan, compile_forwards=True, kernel_cache=None, progress=None)
    assert getattr(config, field) == folder


@pytest.mark.parametrize("name,files,speculation,message", [
    ("qwen38", ("config.json", "model.safetensors"), True, "qwen3.8-flash loads no external draft"),
    ("muse_glimmer_nvfp4", ("config.json",), True, "lacks model.safetensors"),
    ("muse_glimmer_nvfp4", ("config.json", "model.safetensors"), False, "requires speculation"),
])
def test_a_draft_folder_is_validated(monkeypatch, tmp_path, name, files, speculation, message):
    from ignition.errors import UsageError

    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(UsageError, match=message):
        _dflash_plan(tmp_path, _draft_folder(tmp_path, *files), speculation=speculation, name=name)


def test_recipe_and_draft_model_are_export_flags():
    from pathlib import Path

    from ignition.cli import _parser

    args = _parser().parse_args(["export", "/ckpt", "--recipe", "qwen38", "--draft-model", "/draft"])
    assert args.recipe_name == "qwen38" and args.draft_model == Path("/draft")
    with pytest.raises(SystemExit):
        _parser().parse_args(["debug-serve", "/ckpt", "--recipe", "qwen38"])


def test_multi_host_export_rejects_a_draft_folder(monkeypatch, tmp_path):
    from ignition.cli import _parser
    from ignition.cli.serve import export
    from ignition.errors import UsageError

    monkeypatch.setenv("HOME", str(tmp_path))
    args = _parser().parse_args(["export", str(tmp_path), "--ranks", "2", "--draft-model", str(tmp_path)])
    with pytest.raises(UsageError, match="--draft-model applies to single-host export"):
        export(args)


def test_qwen38_dflash2_loads_a_draft_folder_or_the_pinned_download(monkeypatch, tmp_path):
    """qwen38 reads `--draft-model` only for DFlash2 proposals; its MTP module is part of the target."""
    from dataclasses import replace

    import huggingface_hub

    from ignition.errors import UsageError
    from hyperflare_recipes.recipes.qwen38 import draft_config

    monkeypatch.setenv("HOME", str(tmp_path))
    folder = _draft_folder(tmp_path, "config.json", "model.safetensors")
    configuration = Configuration(tmp_path / "config.toml", {}, exists=True)
    recipe = next(recipe for recipe in recipes() if recipe.name == "qwen38")
    model = ResolvedModel(recipe, recipe.checkpoints[0])
    host = Host((planning.Gpu(0, "Blackwell", "GPU-0", 256 << 30, 250 << 30, (12, 0)),), None)

    def plan(method, draft_model):
        return derive(configuration, model, host, gpus="0", concurrency=Setting(4, "test"),
                      speculation=replace(recipe.speculation, method=method), draft_model=draft_model)

    pinned = tmp_path / "pinned"
    downloads = []

    def download(repository, **options):
        downloads.append((repository, options["revision"], options["allow_patterns"]))
        return str(pinned)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    prepare = lambda snapshot, config, **options: config
    monkeypatch.setitem(sys.modules, "hyperflare_recipes.recipes.qwen38.bootstrap", SimpleNamespace(
        PreparationConfig=lambda **options: SimpleNamespace(**options), prepare_model=prepare, prepare_rank=prepare))

    def prepared(plan):
        return recipe.prepare(tmp_path / "target", plan, compile_forwards=True, kernel_cache=None, progress=None)

    assert prepared(plan("dflash2", folder)).draft_snapshot == folder and not downloads
    assert prepared(plan("dflash2", None)).draft_snapshot == pinned
    assert downloads == [(draft_config.REPOSITORY, draft_config.REVISION, ("config.json", "model.safetensors"))]
    with pytest.raises(UsageError, match="qwen3.8-flash loads no external draft"):
        plan("mtp", folder)
    (folder / "model.safetensors").unlink()
    with pytest.raises(UsageError, match="lacks model.safetensors"):
        plan("dflash2", folder)


def _dense_qwen(tmp_path, alias="daisyrose-27b"):
    recipe = next(recipe for recipe in recipes() if recipe.name == "qwen38_dense")
    checkpoint = next(checkpoint for checkpoint in recipe.checkpoints if checkpoint.alias == alias)
    host = Host((planning.Gpu(0, "Blackwell", "GPU-0", 256 << 30, 250 << 30, (12, 0)),), None)
    configuration = Configuration(tmp_path / "config.toml", {}, exists=True)

    def plan(method, draft_model=None, **changes):
        from dataclasses import replace

        speculation = replace(recipe.speculation, method=method, **changes)
        return derive(configuration, ResolvedModel(recipe, checkpoint), host, gpus="0",
                      concurrency=Setting(4, "test"), speculation=speculation, draft_model=draft_model)

    return recipe, plan


def test_dense_qwen_loads_the_draft_its_method_pins_or_a_dspark_draft_folder(monkeypatch, tmp_path):
    """DSpark reads `--draft-model` or its pinned download; DFlash2 downloads its own pin and accepts no folder."""
    import huggingface_hub

    from ignition.errors import UsageError
    from hyperflare_recipes.recipes.qwen38_dense import draft_config, dspark_config

    monkeypatch.setenv("HOME", str(tmp_path))
    folder = _draft_folder(tmp_path, "config.json", "model.safetensors")
    recipe, plan = _dense_qwen(tmp_path)
    pinned = tmp_path / "pinned"
    downloads = []

    def download(repository, **options):
        downloads.append((repository, options["revision"], options["allow_patterns"]))
        return str(pinned)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setitem(sys.modules, "hyperflare_recipes.recipes.qwen38_dense.bootstrap", SimpleNamespace(
        PreparationConfig=lambda **options: SimpleNamespace(**options),
        prepare=lambda snapshot, config, **options: config))

    def prepared(plan):
        return recipe.prepare(tmp_path / "target", plan, compile_forwards=True, kernel_cache=None, progress=None)

    files = ("config.json", "model.safetensors")
    from_folder = prepared(plan("dspark", folder))
    assert from_folder.draft_snapshot == folder and from_folder.speculative_method == "dspark" and not downloads
    assert prepared(plan("dspark")).draft_snapshot == pinned
    assert downloads == [("RadixArk/Qwen3.8-27B-DSpark", "b9a5dbdf03bc999c6c73c426b19c2d9041cea393", files)]
    assert downloads[0][:2] == (dspark_config.REPOSITORY, dspark_config.REVISION)
    default = prepared(plan("dflash2"))
    assert default.draft_snapshot == pinned and default.speculative_method == "dflash2"
    assert downloads[1] == (draft_config.REPOSITORY, draft_config.REVISION, files)
    with pytest.raises(UsageError, match="daisyrose-27b loads no external draft"):
        plan("dflash2", folder)
    with pytest.raises(UsageError, match="lacks model.safetensors"):
        (folder / "model.safetensors").unlink()
        plan("dspark", folder)


def test_dense_qwen_dspark_costs_and_refusals(tmp_path):
    from dataclasses import replace

    from ignition.errors import UsageError
    from ignition.preparation.selection import BenchmarkSelection

    recipe, plan = _dense_qwen(tmp_path)
    dspark, dflash = plan("dspark"), plan("dflash2")
    # The plans hold four image slots, whose rotary offset makes each continuation row 256 bytes larger.
    assert (dspark.costs.state_row_bytes, dspark.costs.page_bytes) == (166_341_120, 5_505_024)
    assert (dflash.costs.state_row_bytes, dflash.costs.page_bytes) == (193_866_240, 4_194_304)
    assert dspark.costs.graph_bytes == dflash.costs.graph_bytes
    assert dflash.weights_bytes - dspark.weights_bytes == 3_953_666_560 - 3_714_705_920
    assert recipe.draft_token_limit("dspark") == 7 and recipe.draft_token_limit("dflash2") == 15
    with pytest.raises(UsageError, match="does not prepare this proposal head format with --speculative-method dspark"):
        plan("dspark", draft_head_quantization="mxfp8")
    with pytest.raises(UsageError, match="--draft-body-quantization mxfp8: .* does not prepare this draft body format"):
        plan("dspark", draft_body_quantization="mxfp8")
    study = BenchmarkSelection(batches=(1,), speculation_study=True)
    with pytest.raises(UsageError, match="speculation studies require Qwen3.8-27B DFlash2"):
        replace(dspark, benchmark_selection=study)
    assert replace(dflash, benchmark_selection=study).benchmark_selection is study
    assert plan("dflash2", draft_head_quantization="mxfp8").speculation.draft_head_quantization == "mxfp8"
