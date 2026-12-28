# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse-Glimmer checkpoints with NVFP4 embeddings and a per-tensor FP8 output head."""

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import prompt_logprobs
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Projection
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.components.window_attention import commit_window, stage_windows
from hyperflare_recipes.recipes import ResolvedModel
from hyperflare_recipes.recipes.muse_glimmer.attention import projection_activation_mode
from hyperflare_recipes.recipes.muse_glimmer.config import ModelConfig, PREFIX
from hyperflare_recipes.recipes.muse_glimmer.recipe import RECIPE, inspect_replacement
from hyperflare_recipes.recipes.muse_glimmer.weights import GlimmerLoader
from ignition.cli.config import Configuration
from ignition.cli.preparation import Host, derive
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.planning import Gpu
from tests.components.test_tensor_fp8_memory import session, weight  # noqa: F401

from .test_muse_glimmer_mixed_precision import _base_config

HEAD_ELEMENTS = 202048 * 6656
EMBEDDING = PREFIX + ".embed_tokens"


def _fp8_head_config():
    raw = _base_config(mixed_qad=True, lm_head_mode="bf16", kv_algo="FP8")
    raw["quantization_config"]["quantized_layers"].update({
        EMBEDDING: {"quant_algo": "NVFP4", "group_size": 16},
        "lm_head": {"quant_algo": "FP8"},
    })
    return raw


def _checkpoint(tmp_path, raw):
    (tmp_path / "config.json").write_text(json.dumps(raw))
    return inspect_replacement(tmp_path, replace(RECIPE.checkpoints[0], repository="original-el8/qad"))


def _host(count):
    return Host(tuple(Gpu(i, "Blackwell", f"GPU-{i}", 96 << 30, 95 << 30, (12, 0)) for i in range(count)), None)


@pytest.mark.parametrize("raw", [
    _fp8_head_config(),
    _base_config(mixed_qad=True, lm_head_mode="bf16", kv_algo="FP8"),
], ids=["fp8-head", "bf16-head"])
def test_qad_layouts_plan_full_context_with_bf16_kv(tmp_path, raw):
    checkpoint = _checkpoint(tmp_path, raw)
    plan = derive(Configuration(tmp_path / "config.toml", {}, exists=True),
                  ResolvedModel(RECIPE, checkpoint), _host(1), gpus="0",
                  parameters=replace(RECIPE.parameters, max_concurrency=16))
    assert plan.fits
    assert plan.context == 1_048_576
    assert plan.parameters.kv_cache_dtype.dtype == "bf16"


def test_fp8_head_is_counted_with_its_scale_plane(tmp_path):
    raw = _fp8_head_config()
    fp8 = _checkpoint(tmp_path, raw)
    raw["quantization_config"]["quantized_layers"]["lm_head"] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    fp4 = _checkpoint(tmp_path, raw)
    # Packed per-tensor FP8 holds one byte per weight and a 1/32 scale plane; FP4 holds 18/32 byte.
    assert fp8.device_bytes - fp4.device_bytes == HEAD_ELEMENTS * 15 // 32
    assert fp8.expansion_bytes == fp4.expansion_bytes == RECIPE.checkpoints[0].expansion_bytes


def test_fp8_head_is_refused_on_two_gpus(tmp_path):
    checkpoint = _checkpoint(tmp_path, _fp8_head_config())
    with pytest.raises(UsageError, match="per-tensor FP8 lm_head supports one GPU only"):
        derive(Configuration(tmp_path / "config.toml", {}, exists=True),
               ResolvedModel(RECIPE, checkpoint), _host(2), gpus="0,1", parameters=RECIPE.parameters)
    with pytest.raises(UsageError, match="per-tensor FP8 lm_head supports one GPU only"):
        RECIPE.parameters.validate(ParameterContext(
            recipe=RECIPE, checkpoint=checkpoint, world_size=2, root=RECIPE.parameters))


@pytest.mark.parametrize("name,entry", [
    (EMBEDDING, {"quant_algo": "FP8"}),
    (EMBEDDING, {"quant_algo": "NVFP4", "group_size": 32}),
    ("lm_head", {"quant_algo": "FP8", "group_size": 128}),
    ("lm_head", {"quant_algo": "NVFP4", "group_size": 16}),
    (f"{PREFIX}.layers.0.self_attn.o_proj", {"quant_algo": "FP8"}),
])
def test_unsupported_declarations_are_rejected(name, entry):
    raw = _fp8_head_config()
    raw["quantization_config"]["quantized_layers"][name] = entry
    with pytest.raises(ValueError, match=name):
        ModelConfig.from_dict(raw)


def _loader(raw):
    loader = GlimmerLoader.__new__(GlimmerLoader)
    loader.quantization = raw["quantization_config"]["quantized_layers"]
    loader._sources = {"lm_head.weight": torch.empty((202048, 6656), dtype=torch.float8_e4m3fn, device="meta")}
    loader.calls = []

    def load_linear_group(prefixes, **options):
        loader.calls.append((prefixes, options))
        return "packed"

    loader.load_linear_group = load_linear_group
    return loader


def test_loader_requests_an_unpadded_fp8_head():
    config = ModelConfig.from_dict(_fp8_head_config())
    loader = _loader(_fp8_head_config())
    assert loader.load_head(*config.vocabulary_partition(TensorParallelShard(0, 1))) == "packed"
    assert loader.calls == [(("lm_head",), {"row_ranges": ((0, 202048),)})]
    for rank in (0, 1):
        with pytest.raises(ValueError, match="per-tensor FP8 lm_head supports one GPU only"):
            loader.load_head(*config.vocabulary_partition(TensorParallelShard(rank, 2)))


def test_meta_layer_keeps_its_precision_and_reads_no_kv_scale():
    from b12x.gemm.blockscaled import NVFP4LinearWeight

    raw = _base_config()
    loader = _loader(raw)
    loader.load_linear = lambda *args, **options: "packed"
    loader.load_tensors = lambda names, **options: ("norm",) * 4
    layer = loader.load_layer(0, ModelConfig.from_dict(raw), TensorParallelShard(0, 1))
    assert layer.k_scale is None and layer.v_scale is None
    assert [options["scale_name"] for _, options in loader.calls if "scale_name" in options] == ["weight_scale"] * 2
    uncalibrated = NVFP4LinearWeight.__new__(NVFP4LinearWeight)
    object.__setattr__(uncalibrated, "activation_global_scale", None)
    assert projection_activation_mode(uncalibrated) == "a16"


@pytest.mark.parametrize("gather", [True, False], ids=["target-and-resume", "draft-shortlist"])
def test_vocabulary_projection_uses_the_fp8_head(session, weight, gather):  # noqa: F811
    source = torch.empty((8, 128), dtype=torch.bfloat16)
    logits = torch.empty((8, 128), dtype=torch.bfloat16)
    head = PreparedVocabularyProjection(
        source, weight, logits, logits, runtime=None, session=session, coordinator=None, name="head",
        activation_mode=projection_activation_mode(weight), gather=gather)
    assert isinstance(head.projection, TensorFP8Projection)


def test_prompt_scoring_uses_the_fp8_head(monkeypatch, session, weight):  # noqa: F811
    monkeypatch.setattr(prompt_logprobs, "PreparedPromptReduction", lambda *args, **options: None)
    source = torch.empty((8, 128), dtype=torch.bfloat16)
    outputs = SimpleNamespace(targets=None, values=None)
    scoring = prompt_logprobs.PreparedPromptScoring(
        source, weight, outputs, None, vocabulary=128, session=session, name="prompt")
    assert all(isinstance(projection, TensorFP8Projection) for _, projection, _ in scoring.parts)


def test_converted_core_rebuilds_without_the_head_format(tmp_path):
    parameters = replace(RECIPE.parameters, online_mxfp8=replace(RECIPE.parameters.online_mxfp8, enabled=True))

    def validate(checkpoint):
        parameters.validate(ParameterContext(recipe=RECIPE, checkpoint=checkpoint, world_size=1, root=parameters))

    # A rebuild copies the registered checkpoint and replaces only its repository.
    validate(replace(RECIPE.checkpoints[0], repository="original-el8/qad"))
    for checkpoint in (RECIPE.checkpoints[0], _checkpoint(tmp_path, _fp8_head_config())):
        with pytest.raises(UsageError, match="--online-mxfp8 requires"):
            validate(checkpoint)


@pytest.mark.parametrize("enabled", [False, True])
def test_head_conversion_is_recorded_only_when_enabled(enabled):
    parameters = replace(RECIPE.parameters, online_mxfp8=replace(RECIPE.parameters.online_mxfp8, enabled=enabled))
    context = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], world_size=1, root=parameters)
    recorded = {key: value for key, _, value in parameters.manifest_parameters(context)}
    assert ("online_mxfp8" in recorded) == enabled
    assert RECIPE.parameters.from_manifest(recorded).online_mxfp8.enabled == enabled


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_windows_without_a_scale_store_the_values_themselves(dtype):
    tokens = (torch.arange(4 * 8).reshape(4, 1, 8) - 16).to(torch.bfloat16) * 0.25
    history = torch.zeros((2, 4, 1, 8), dtype=dtype)
    commit_window(history, tokens[:2], torch.tensor(1), torch.tensor(0), torch.tensor(2))
    staged = torch.ones((1, 8, 1, 8), dtype=dtype)
    metadata = SimpleNamespace(starts=torch.tensor([2]), lengths=torch.tensor([2]), state_rows=torch.tensor([1]),
                               query_start_loc=torch.tensor([0, 2]))
    stage_windows(history, tokens[2:], staged, metadata)
    assert torch.equal(staged[0, :4], tokens.to(dtype))
    assert not staged[0, 4:].float().any()
