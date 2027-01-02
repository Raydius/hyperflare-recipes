# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fork tests for Muse Glimmer --online-mxfp8 rebuild exemption and manifest invariance."""

from dataclasses import replace
import json

import pytest

from ignition.errors import UsageError
from ignition.parameters import ParameterContext

from hyperflare_recipes.recipes.muse_glimmer.config import PREFIX
from hyperflare_recipes.recipes.muse_glimmer.recipe import RECIPE, inspect_replacement


def _fp8_head_config():
    qlayers = {
        PREFIX + ".embed_tokens": {"quant_algo": "NVFP4", "group_size": 16},
        "lm_head": {"quant_algo": "FP8"},
    }
    for layer in range(52):
        base = f"{PREFIX}.layers.{layer}"
        for role in ("q", "k", "v", "gate", "o"):
            qlayers[f"{base}.self_attn.{role}_proj"] = {"quant_algo": "MXFP8", "group_size": 32}
        for role in ("gate", "up", "down"):
            qlayers[f"{base}.mlp.{role}_proj"] = {"quant_algo": "NVFP4", "group_size": 16}
    for layer in range(50):
        vbase = f"model.vision_tower.layers.{layer}"
        for role in ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc1", "mlp.fc2"):
            qlayers[f"{vbase}.{role}"] = {"quant_algo": "MXFP8", "group_size": 32}
    return {
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "image_token_id": 200092,
        "video_token_id": 200091,
        "out_hidden_size": 6144,
        "projector_hidden_size": 4096,
        "projector_hidden_act": "gelu",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_activation": "silu",
            "attention_bias": False,
            "tie_word_embeddings": False,
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "num_hidden_layers": 52,
            "vocab_size": 202048,
            "sliding_window": 2048,
            "layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * 13,
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0] * 13,
            "rope_parameters": {"rope_type": "default"},
            "rms_norm_eps": 1e-6,
            "post_norm_eps": 1e-6,
            "qk_scale_factor": 1.0,
            "output_multiplier": 1.0,
            "final_logit_softcapping": 30.0,
            "max_position_embeddings": 1_048_576,
            "eos_token_id": [200001, 200008],
        },
        "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_size": 1536,
            "intermediate_size": 8960,
            "num_attention_heads": 16,
            "num_hidden_layers": 50,
            "patch_size": 14,
            "patch_temporal": 2,
            "merge_size": 2,
            "pos_emb_height": 32,
            "pos_emb_width": 32,
            "hidden_act": "gelu",
            "layer_types": ["window_attention"] * 46 + ["full_attention"] * 4,
            "layer_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0},
        },
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": "FP8",
            "quantized_layers": qlayers,
        },
    }


def _checkpoint(tmp_path, raw):
    folder = tmp_path / "checkpoint"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(raw))
    checkpoint = inspect_replacement(folder, RECIPE.checkpoints[0])
    assert checkpoint is not None
    return checkpoint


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
