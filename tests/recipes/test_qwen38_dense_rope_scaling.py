# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""YaRN rotary scaling of the dense Qwen3.8 target, selected by the checkpoint's own text configuration."""

import json
import math

import pytest
import torch

from ignition import planning
from ignition.errors import UsageError
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.qwen38.recipe import Qwen38Checkpoint
from hyperflare_recipes.recipes.qwen38_dense.decoder import rotary_embeddings, rotary_frequencies

NATIVE = {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25,
          "rope_theta": 10000000, "rope_type": "default"}
# The DaisyRose model card's block for a 1,048,576-token context.
YARN = {**NATIVE, "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 262144}
POSITIONS = torch.tensor([0, 1, 4095, 262143, 262144, 262145, 524287, 999999, 1048575])


def _directory(path, rope):
    path.mkdir()
    (path / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {"head_dim": 256, "max_position_embeddings": 262144, "rope_parameters": rope}}))
    return path


def test_a_daisyrose_yarn_directory_serves_the_extended_context_and_reports_its_rotary(tmp_path):
    model = resolve(str(_directory(tmp_path / "daisyrose-yarn", YARN)), recipe_name="qwen38_dense")
    assert model.recipe.name == "qwen38_dense" and isinstance(model.checkpoint, Qwen38Checkpoint)
    assert model.checkpoint.context == 1_048_576 and dict(model.checkpoint.rope_parameters) == YARN
    native = resolve(str(_directory(tmp_path / "daisyrose", NATIVE)), recipe_name="qwen38_dense")
    assert native.checkpoint.context is None
    gpu = planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0000", 96 << 30, 95 << 30, (12, 0))
    plan = planning.plan(model.recipe, model.checkpoint, (gpu,), selected=(0,), reserve_bytes=0,
                         parameters=model.recipe.parameters.without_speculation())
    report = plan.to_dict()
    assert report["checkpoint_context"] == 1_048_576 and report["rope_parameters"] == YARN


def test_an_unimplemented_rope_type_is_a_usage_error_naming_it(tmp_path):
    with pytest.raises(UsageError, match="rope_type"):
        resolve(str(_directory(tmp_path / "longrope", {**YARN, "rope_type": "longrope"})), recipe_name="qwen38_dense")


def test_yarn_tables_match_the_reference_rotary_embedding_through_the_extended_context():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    config = Qwen3_5TextConfig(head_dim=256, hidden_size=5120, num_attention_heads=24,
                               max_position_embeddings=262144, rope_parameters=dict(YARN))
    inverse, scale = rotary_frequencies(YARN, 256, torch.device("cpu"))
    assert round(scale, 4) == round(0.1 * math.log(4.0) + 1.0, 4) == 1.1386
    cosine, sine = rotary_embeddings(POSITIONS, inverse, scale=scale)
    reference = Qwen3_5TextRotaryEmbedding(config)
    want_cosine, want_sine = reference(torch.empty(1, len(POSITIONS), 256, dtype=torch.bfloat16), POSITIONS[None])
    torch.testing.assert_close(cosine, want_cosine[0], atol=0, rtol=0)
    torch.testing.assert_close(sine, want_sine[0], atol=0, rtol=0)
    assert torch.equal(cosine[0], torch.full_like(cosine[0], scale))


def test_native_tables_are_the_unscaled_frequencies_bit_for_bit():
    inverse, scale = rotary_frequencies(NATIVE, 256, torch.device("cpu"))
    native = 1.0 / (10000000 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    assert scale is None and torch.equal(inverse, native)
    embedding = torch.cat((POSITIONS.float()[:, None] * native[None, :],) * 2, dim=-1)
    cosine, sine = rotary_embeddings(POSITIONS, inverse)
    assert torch.equal(cosine, embedding.cos().bfloat16()) and torch.equal(sine, embedding.sin().bfloat16())
