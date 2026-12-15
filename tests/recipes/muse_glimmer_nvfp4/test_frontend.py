# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from hyperflare_recipes.recipes.muse_glimmer_nvfp4.frontend import image_settings

# The image processor and vision fields of original-el8/Muse-Glimmer-30B-NVFP4 that the frontend reads.
PROCESSOR = {
    "processor_class": "MuseGlimmerProcessor",
    "image_processor": {
        "image_processor_type": "MuseGlimmerImageProcessor", "patch_size": 14, "merge_size": 2,
        "temporal_patch_size": 2, "max_image_tokens": 4096, "resample": 1,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "rescale_factor": 1 / 255,
        "do_resize": True, "do_rescale": True, "do_normalize": True, "do_convert_rgb": True,
    },
}
MODEL = {
    "model_type": "muse_glimmer", "image_token_id": 200092, "video_token_id": 200091,
    "vision_config": {"patch_size": 14, "merge_size": 2, "patch_temporal": 2,
                      "pos_emb_height": 32, "pos_emb_width": 32},
}

EXPECTED = {"windowed_patch": dict(
    max_image_tokens=4096, image_mean=[0.5] * 3, image_std=[0.5] * 3,
    envelope=dict(start_token="<|image_start|>", end_token="<|image_end|>"))}


def _snapshot(tmp_path, processor=PROCESSOR, model=MODEL):
    (tmp_path / "processor_config.json").write_text(json.dumps(processor))
    (tmp_path / "config.json").write_text(json.dumps(model))
    return tmp_path


def test_image_settings_carry_the_windowed_patch_fields(tmp_path):
    assert image_settings(_snapshot(tmp_path)) == EXPECTED


def test_image_settings_reject_an_unsupported_processor(tmp_path):
    processor = json.loads(json.dumps(PROCESSOR))
    processor["image_processor"]["patch_size"] = 16
    with pytest.raises(ValueError, match="unsupported Muse Glimmer image processor patch_size"):
        image_settings(_snapshot(tmp_path, processor=processor))
    model = json.loads(json.dumps(MODEL))
    model["vision_config"]["pos_emb_height"] = 64
    with pytest.raises(ValueError, match="unsupported Muse Glimmer vision configuration pos_emb_height"):
        image_settings(_snapshot(tmp_path, model=model))


def test_image_settings_encode_the_windowed_patch_profile(tmp_path):
    pytest.importorskip("flare_heliopause")
    from ignition.preparation.core_proto import serving
    from ignition.preparation.runtime_core_pb2 import ModelIndex
    from tests.preparation.test_frontend_metadata import server

    source = server()
    source["frontend"] = dict(source["frontend"], image=image_settings(_snapshot(tmp_path)))
    index = ModelIndex()
    serving(index, source)
    assert index.frontend.image.WhichOneof("profile") == "windowed_patch"
    assert index.frontend.image.windowed_patch.max_image_tokens == 4096
    assert index.frontend.image.windowed_patch.envelope.start_token == "<|image_start|>"
    assert index.frontend.image.windowed_patch.envelope.end_token == "<|image_end|>"
