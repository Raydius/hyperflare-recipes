# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Muse Spark's recipient-header prompt syntax plus windowed-patch images for Muse Glimmer.

Helios expands each image into `<|patch|>` feature tokens between `<|image_start|>` and
`<|image_end|>` and stages the vision tower's 32x32-patch window boundaries. The feature token is
`FrontendContract.image_tokens.feature_token`; Helios's windowed-patch processor fixes patch size 14
and merge size 2, which `image_settings` requires of the checkpoint.
"""

import json
from pathlib import Path

from ignition.preparation import runtime_core_pb2 as p
from hyperflare_recipes.recipes.muse_spark.frontend import FRONTEND as _SPARK_FRONTEND
from hyperflare_recipes.recipes.muse_spark.frontend import prepare_frontend as _prepare_spark_frontend
from hyperflare_recipes.recipes.muse_spark.frontend import runtime_assets as _runtime_assets

TEMPLATE_PATCH = Path(__file__).with_name("assets") / "chat_template.patch.json"

FRONTEND = dict(
    _SPARK_FRONTEND,
    image_preparation=p.WINDOWED_PATCH_IMAGE_PREPARATION,
    image_layout=p.WINDOWED_IMAGE_LAYOUT,
    image_tokens=dict(feature_token=200092, span=None),
    rejected_tokens=[200091],
)


def _expected(config, values, label):
    for key, expected in values.items():
        value = config.get(key)
        if value != expected or (type(expected) in (bool, int) and type(value) is not type(expected)):
            raise ValueError(f"unsupported {label} {key}")


def image_settings(snapshot):
    """Validate the checkpoint's image processor and return the settings the native frontend consumes."""
    snapshot = Path(snapshot)
    config = json.loads((snapshot / "processor_config.json").read_text())
    model = json.loads((snapshot / "config.json").read_text())
    _expected(config, {"processor_class": "MuseGlimmerProcessor"}, "Muse Glimmer processor")
    image = config["image_processor"]
    _expected(image, {"image_processor_type": "MuseGlimmerImageProcessor", "patch_size": 14,
        "merge_size": 2, "temporal_patch_size": 2, "max_image_tokens": 4096, "resample": 1,
        "image_mean": [0.5] * 3, "image_std": [0.5] * 3}, "Muse Glimmer image processor")
    optional = {"rescale_factor": 1 / 255,
        "do_resize": True, "do_rescale": True, "do_normalize": True, "do_convert_rgb": True}
    _expected(image, {key: value for key, value in optional.items() if key in image}, "Muse Glimmer image processor")
    _expected(model, {"model_type": "muse_glimmer", "image_token_id": 200092, "video_token_id": 200091},
              "Muse Glimmer model configuration")
    _expected(model["vision_config"], {"patch_size": 14, "merge_size": 2, "patch_temporal": 2,
        "pos_emb_height": 32, "pos_emb_width": 32}, "Muse Glimmer vision configuration")
    return {"windowed_patch": dict(max_image_tokens=4096, image_mean=image["image_mean"],
        image_std=image["image_std"], envelope=dict(start_token="<|image_start|>", end_token="<|image_end|>"))}


def prepare_frontend(snapshot, *, eos_token_ids):
    settings = _prepare_spark_frontend(snapshot, eos_token_ids=eos_token_ids)
    settings["image"] = image_settings(snapshot)
    return settings


def runtime_assets(snapshot):
    return _runtime_assets(snapshot, patch=TEMPLATE_PATCH)
