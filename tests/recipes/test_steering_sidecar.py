# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, validation, and subspace-projection tests for Qwen3.8 steering sidecars."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, RotaryBatchInputs
from hyperflare_recipes.components.steering import (
    bind_steering_contract,
    gather_token_steering_scale,
    project_subspace_steering,
)
from hyperflare_recipes.recipes.qwen38 import contract as qw_contract
from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs as QwenDecoderInputs
from hyperflare_recipes.recipes.qwen38.recipe import Qwen38Parameters
from hyperflare_recipes.recipes.qwen38.steering import (
    DEFAULT_HIDDEN_SIZE as QW_HIDDEN,
    SUBSPACE_RANK as QW_RANK,
    SteeringSidecar as QwenSteeringSidecar,
    steer_attention as qw_steer_attention,
)

EXPECTED_TEXT_FORWARD_KINDS = (
    "prefill",
    "terminal_prefill",
    "scored_prefill",
    "decode",
    "speculative",
    "mixed",
    "resume",
)
EXPECTED_NON_STEERED_KINDS = ("init", "restore", "snapshot", "vision")


def _write_qwen_sidecar(
    path: Path,
    *,
    num_layers: int = 48,
    bad_ortho: bool = False,
    neg_strength: bool = False,
    all_zero: bool = False,
    zero_basis_with_pos_strength: bool = False,
) -> Path:
    g = torch.Generator().manual_seed(1234)
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(num_layers):
        raw = torch.randn((QW_RANK, QW_HIDDEN), generator=g, dtype=torch.float32)
        q, _ = torch.linalg.qr(raw.t(), mode="reduced")
        basis = q.t().contiguous()
        if bad_ortho and layer == 5:
            basis[1] = basis[0]
        if zero_basis_with_pos_strength and layer == 2:
            basis.zero_()
        if all_zero:
            strength = 0.0
        elif neg_strength and layer == 3:
            strength = -0.5
        else:
            strength = 0.0 if layer == 0 else (0.15 + 0.01 * layer)
        tensors[f"layers.{layer}.strength"] = torch.tensor(strength, dtype=torch.float32)
        tensors[f"layers.{layer}.basis"] = basis
    save_file(tensors, str(path))
    return path


def test_paged_batch_padding_and_live_scales() -> None:
    dev = torch.device("cpu")
    b_off = BatchInputs.allocate(16, 4, dev, capacity=4, steering=False)
    assert "steering_scales" not in b_off.buffers()
    r_off = RotaryBatchInputs.allocate(16, 4, dev, capacity=4)
    assert "prefill_positions" in r_off.buffers()
    assert "steering_scales" not in r_off.buffers()

    b_on = BatchInputs.allocate(16, 4, dev, capacity=4, steering=True)
    assert b_on.buffers()["steering_scales"].shape == (4,)
    assert b_on.buffers()["steering_scales"].dtype == torch.float32

    meta = Metadata.allocate(8, 2, 4, dev, steering=True)
    assert meta.steering_scale is not None and meta.steering_scale.shape == (8, 1)
    starts = torch.tensor([0, 10], dtype=torch.int64)
    lengths = torch.tensor([3, 2], dtype=torch.int32)
    state_rows = torch.tensor([1, 2], dtype=torch.int64)
    pages = torch.zeros((2, 4), dtype=torch.int32)
    tokens = torch.arange(6, dtype=torch.int64).view(2, 3)
    scales = torch.tensor([0.25, 0.75], dtype=torch.float32)
    meta.set(starts, lengths, state_rows, pages, tokens, torch.tensor([2], dtype=torch.int32), steering_scales=scales)
    expected = torch.tensor([0.25, 0.25, 0.25, 0.75, 0.75, 0.0, 0.0, 0.0], dtype=torch.float32)
    assert torch.equal(meta.steering_scale.squeeze(1), expected)

    packed = Metadata.pack(
        starts, lengths, state_rows, pages, tokens, torch.tensor([2], dtype=torch.int32),
        token_capacity=8, steering_scales=scales,
    )
    assert packed.steering_scale is not None
    assert torch.equal(packed.steering_scale.squeeze(1), expected)


def test_qwen38_sidecar_validation_nonzero_basis_and_rank2_projection(tmp_path: Path) -> None:
    syn = _write_qwen_sidecar(tmp_path / "qw_ok.safetensors")
    sc = QwenSteeringSidecar.load(syn, torch.device("cpu"))
    assert len(sc.layers) == 48
    assert sc.layers[0].strength == 0.0

    with pytest.raises(ValueError, match="orthogonal"):
        QwenSteeringSidecar.load(_write_qwen_sidecar(tmp_path / "bad_o.safetensors", bad_ortho=True), torch.device("cpu"))
    with pytest.raises(ValueError, match="negative-strength"):
        QwenSteeringSidecar.load(_write_qwen_sidecar(tmp_path / "bad_s.safetensors", neg_strength=True), torch.device("cpu"))
    with pytest.raises(ValueError, match="at least one positive-strength"):
        QwenSteeringSidecar.load(_write_qwen_sidecar(tmp_path / "zero.safetensors", all_zero=True), torch.device("cpu"))
    with pytest.raises(ValueError, match="all-zero basis"):
        QwenSteeringSidecar.load(
            _write_qwen_sidecar(tmp_path / "zero_basis.safetensors", zero_basis_with_pos_strength=True),
            torch.device("cpu"),
        )

    layer = sc.layers[7]
    scales = torch.tensor([-0.0, 1.0, 0.0, 0.5], dtype=torch.float32)
    req_ids = torch.tensor([0, 3, -1, 99, 1, 1], dtype=torch.int32)
    query_pos = torch.tensor([0, 5, -1, -1, 2, -1], dtype=torch.int32)
    ts = gather_token_steering_scale(scales, req_ids, query_pos >= 0)
    # Last token has req_ids==1 (scale 1.0) but query_pos==-1 (padded), so its scale is masked to 0.0.
    assert torch.equal(ts.squeeze(1), torch.tensor([0.0, 0.5, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32))

    g = torch.Generator().manual_seed(99)
    replicated_out = torch.randn((6, QW_HIDDEN), generator=g, dtype=torch.bfloat16)
    out = qw_steer_attention(replicated_out, layer, ts)
    for r in (0, 2, 3, 5):
        assert torch.equal(out[r].view(torch.uint16), replicated_out[r].view(torch.uint16))

    q = layer.basis
    p_mat = torch.eye(QW_HIDDEN, dtype=torch.float32) - layer.strength * (q.t() @ q)
    out_fp32 = project_subspace_steering(replicated_out.float(), q, layer.strength, ts)
    assert torch.allclose(out_fp32[4], replicated_out[4].float() @ p_mat.t(), atol=1e-5, rtol=1e-5)

    ctx = ParameterContext(gpus=(), world_size=4, checkpoint=None, root=None)
    Qwen38Parameters(steering_sidecar=str(syn)).validate(ctx)
    with pytest.raises(UsageError, match="cannot accompany --shard-hyperconnections"):
        Qwen38Parameters(steering_sidecar=str(syn), shard_hyperconnections=True).validate(ctx)


def _build_qwen_bootstrap_signatures(steering: bool) -> tuple[dict[str, SimpleNamespace], dict[str, torch.Tensor]]:
    """Construct hand-built signatures mirroring the field lists in `qwen38/bootstrap.py`."""
    dev = torch.device("cpu")
    inp = QwenDecoderInputs.allocate(dev, context=4096, tokens=64, capacity=4, steering=steering)
    buffers = dict(inp.buffers())
    buffers["state_pool"] = torch.zeros((8, 64), dtype=torch.uint8)
    buffers["request_pending_token"] = torch.zeros((4, 8), dtype=torch.uint8)
    for k in ("state_source_slots", "state_destination_slots", "state_qsa_slots", "state_accepted_tokens"):
        buffers[k] = torch.zeros(4, dtype=torch.int32)
    buffers["vision_patches"] = torch.zeros((256, 64), dtype=torch.float32)

    forward_fields = (*inp.buffers(), "sampling_grammar_mask")
    state_fields = ("state_source_slots", "state_destination_slots", "state_qsa_slots", "state_accepted_tokens")
    admission_fields = tuple(k for k in c.text_inputs("init") if k not in state_fields)
    snapshot_fields = tuple(f for f in forward_fields if f != "steering_scales")

    sigs: dict[str, SimpleNamespace] = {}
    for k in EXPECTED_TEXT_FORWARD_KINDS:
        sigs[f"qw_{k}"] = SimpleNamespace(
            name=f"qw_{k}", kind=k, batch_size=4, token_count=64,
            token_capacity=6, speculation_enabled=(k != "resume"),
            inputs=forward_fields, outputs=(),
        )
    for k in ("init", "restore", "snapshot"):
        fields = state_fields + (snapshot_fields if k == "snapshot" else ("request_state_rows", *admission_fields))
        if k == "restore":
            fields += ("page_tables",)
        sigs[f"qw_{k}"] = SimpleNamespace(
            name=f"qw_{k}", kind=k, batch_size=4, token_count=1,
            token_capacity=1, speculation_enabled=False,
            inputs=fields, outputs=(),
        )
    sigs["qw_vision"] = SimpleNamespace(
        name="qw_vision", kind="vision", batch_size=1, token_count=256,
        token_capacity=1, speculation_enabled=False,
        inputs=("vision_patches",), outputs=(),
    )
    return sigs, buffers


def test_qwen38_contract_binds_text_forwards_and_excludes_maintenance() -> None:
    pool_qw = SimpleNamespace(
        layout=SimpleNamespace(row_bytes=64, region=lambda _n: SimpleNamespace(offset=0, nbytes=8))
    )
    sigs_qw_off, bufs_qw_off = _build_qwen_bootstrap_signatures(steering=False)
    mc_qw_off = qw_contract.prepare(sigs_qw_off, bufs_qw_off, pool_qw, page_tokens=64, draft_lag=1, steering=False)
    assert "core_parameters" not in mc_qw_off
    for g in mc_qw_off["graphs"]:
        assert all(b["buffer"] != "steering_scales" for b in g["inputs"])

    sigs_qw_on, bufs_qw_on = _build_qwen_bootstrap_signatures(steering=True)
    mc_qw_on = qw_contract.prepare(sigs_qw_on, bufs_qw_on, pool_qw, page_tokens=64, draft_lag=1, steering=True)
    assert mc_qw_on["core_parameters"] == [
        {"name": "steering_scale", "default_value": 0.0, "range": {"min": 0.0, "max": 1.0}}
    ]
    by_kind_qw = {sigs_qw_on[g["graph"]].kind: g for g in mc_qw_on["graphs"]}
    for fk in EXPECTED_TEXT_FORWARD_KINDS:
        sb = [b for b in by_kind_qw[fk]["inputs"] if b["buffer"] == "steering_scales"]
        assert len(sb) == 1 and sb[0]["source"] == p.CORE_PARAMETER and sb[0]["indexing"] == p.SUBMISSION_ROW
    for mk in EXPECTED_NON_STEERED_KINDS:
        assert [b for b in by_kind_qw[mk]["inputs"] if b["buffer"] == "steering_scales"] == []

    assert bind_steering_contract({"prefill": {}}, enabled=False) == ()
