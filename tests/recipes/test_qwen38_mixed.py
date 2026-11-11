# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Joint catalog coverage and dense native-to-role packing for mixed Qwen graphs."""

from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path

import pytest
import torch

from ignition.components.capacity import batch_capacities, mixed_shapes, prefill_capacities
from ignition.parameters import MixedPrefillParameters, SpeculationParameters
from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs, PreparedDecoderState
from hyperflare_recipes.recipes.qwen38.mixed_state import MixedPacking, role_inputs
from hyperflare_recipes.recipes.qwen38.recipe import RECIPE


@pytest.mark.parametrize("concurrency", [1, 2, 3, 8, 64])
@pytest.mark.parametrize("widths", [(1,), (1, 3, 6), tuple(range(1, 9))])
def test_joint_catalog_covers_both_axes_without_cross_product(concurrency, widths):
    prompts = prefill_capacities(4096)
    shapes = mixed_shapes(concurrency, 4096, widths)
    batches = batch_capacities(concurrency)[1:]
    budget = max(batch_capacities(concurrency)[-1], max(widths))
    assert len(shapes) == sum(len(prompts) + sum(w > 1 and b * w <= budget for w in widths) for b in batches)
    assert len(shapes) == len(set(shapes))
    for batch in batches:
        assert {(b, 1, p) for b in (batch,) for p in prompts} <= set(shapes)
        for width in widths:
            assert any(b == batch and w == width for b, w, _ in shapes) == (width == 1 or batch * width <= budget)
    drafts = max(widths) - 1
    params = replace(
        PreparationConfig().parameters,
        max_concurrency=concurrency,
        speculation=replace(RECIPE.speculation, draft_tokens=drafts, mtp_only=drafts > 0,
                            graph_budget=RECIPE.speculation.graph_budget if drafts else None,
                            packed_verification=drafts > 0),
        mixed_prefill=MixedPrefillParameters(enabled=True),
    )
    config = PreparationConfig(parameters=params)
    assert all(p + (b - 1) * w <= config.token_capacity for _, b, w, p in config.mixed_shapes)
    assert all(w == 1 for enabled, _, w, _ in config.mixed_shapes if not enabled)


@pytest.mark.parametrize("mixed", [False, True])
def test_plan_and_preparation_use_identical_catalogs(mixed, monkeypatch):
    from ignition import planning
    from hyperflare_recipes.recipes.qwen38 import bootstrap

    gpu = planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-test", 96 << 30, 95 << 30, (12, 0))
    monkeypatch.setattr(bootstrap, "prepare_model", lambda snapshot, config, **kwargs: config)
    for speculation in (
        None,
        SpeculationParameters(0, max_draft_tokens=7, method="mtp", supported_methods=("mtp", "dflash2")),
        SpeculationParameters(5, max_draft_tokens=7, method="mtp", supported_methods=("mtp", "dflash2")),
        SpeculationParameters(3, max_draft_tokens=7, adaptive=False, method="mtp", supported_methods=("mtp", "dflash2")),
    ):
        params = replace(
            RECIPE.parameters,
            max_concurrency=4,
            speculation=speculation,
            mixed_prefill=MixedPrefillParameters(enabled=mixed),
        )
        plan = planning.plan(RECIPE, RECIPE.checkpoints[0], (gpu,), selected=(0,),
            parameters=params, reserve_bytes=0)
        config = RECIPE.prepare(Path("/checkpoint"), plan, compile_forwards=True, kernel_cache=None, progress=None)
        expected = params.mixed_prefill.shapes(4, 4096, speculation) if mixed else ()
        assert config.mixed_prefill == plan.to_dict()["mixed_prefill"] == mixed
        assert config.mixed_shapes == plan.mixed_shapes == expected
        assert plan.to_dict()["mixed_shapes"] == expected
        assert config.mtp == (speculation is not None)
    base = PreparationConfig().parameters
    assert len(PreparationConfig(
        parameters=replace(
            base,
            speculation=replace(RECIPE.speculation, token_capacity=None),
            mixed_prefill=MixedPrefillParameters(enabled=True),
        )
    ).mixed_shapes) == 14
    assert PreparationConfig(
        parameters=replace(base, max_concurrency=1, speculation=RECIPE.speculation,
                           mixed_prefill=MixedPrefillParameters(enabled=True))
    ).mixed_shapes == ()


def test_mixed_capture_defaults_off_without_changing_speculation():
    base = PreparationConfig().parameters
    for mtp in (False, True):
        config = PreparationConfig(parameters=replace(base, speculation=RECIPE.speculation if mtp else None))
        assert not config.mixed_prefill and config.mixed_shapes == ()
        assert config.token_capacity == config.prefill_chunk_size


def test_prompt_sampling_precedes_draft_scratch_reuse():
    from hyperflare_recipes.recipes.qwen38.mixed_model import DecodeTarget

    logits = torch.zeros((5, 4))
    logits[-1, 2] = 1
    sampled = []
    role = SimpleNamespace(row_slot_ids=torch.tensor([0]), row_generations=torch.tensor([1]),
                           live_rows=torch.tensor([1]), sample_enabled=torch.tensor([1]))
    packing = SimpleNamespace(batch=2, width=2, prompt=role)
    runtime = SimpleNamespace(gdn_partitions=SimpleNamespace(parts=(None, SimpleNamespace(gather=lambda x: x))))
    state = SimpleNamespace(prompt=SimpleNamespace(begin_runtime=lambda _: None),
                            combine_runtime=lambda *_: runtime)
    forward = SimpleNamespace(state=state, embedding_injection=SimpleNamespace(validate_runtime=lambda _: None))
    class Forward:
        def __init__(self):
            self.state = forward.state
            self.embedding_injection = forward.embedding_injection

        def __call__(self, _):
            return logits[:4], logits, SimpleNamespace(residual=logits), None

    class Sampler:
        def run(self, values, **_):
            sampled.append(int(values[0].argmax()))

    decoder = DecodeTarget(SimpleNamespace(logits=logits[:4]), Forward(), Sampler())
    _, target_logits, _, _ = decoder(None, packing)
    assert target_logits.shape == (4, 4)
    logits.fill_(float("nan"))
    assert sampled == [2]


@pytest.mark.parametrize("prompt_row", [-1, 0, 1, 2, 3])
@pytest.mark.parametrize("width", [1, 3, 6])
@pytest.mark.parametrize("functional", [False, True])
def test_packing_preserves_native_row_order_and_physical_slots(prompt_row, width, functional):
    batch, prefill, length = 4, 128, 65
    tokens = prefill + (batch - 1) * width
    inputs = DecoderInputs.allocate("cpu", context=256, tokens=tokens, capacity=batch)
    p, d = role_inputs(inputs, prefill), role_inputs(inputs, batch * width)
    packing = MixedPacking(inputs, p, d, batch, width, prefill)
    inputs.live_rows.fill_(batch)
    inputs.prefill_row.fill_(prompt_row)
    inputs.row_slot_ids.copy_(torch.tensor([2, 0, 3, 1]))
    inputs.row_generations.copy_(torch.tensor([21, 32, 43, 54]))
    inputs.query_lengths.fill_(width)
    if prompt_row >= 0:
        inputs.query_lengths[prompt_row] = length
    inputs.token_ids.copy_(torch.arange(tokens) + 1000)
    if functional:
        packing.functional()
        packing = packing.runtime()
        assert packing.prompt.row_slot_ids is not p.row_slot_ids
        assert packing.decode.row_slot_ids is not d.row_slot_ids
        p, d = packing.prompt, packing.decode
    else:
        packing.upload_roles()
    assert d.row_slot_ids.tolist() == [(-1 if r == prompt_row else s) for r, s in enumerate([2, 0, 3, 1])]
    prompt_ids = torch.full((prefill,), -1)
    if prompt_row >= 0:
        prompt_ids[:length] = 0
        start = int(inputs.query_lengths[:prompt_row].sum())
        assert p.token_ids[:length].tolist() == list(range(1000 + start, 1000 + start + length))
    else:
        assert p.live_rows.item() == 0
    decode_ids = torch.arange(batch).repeat_interleave(width)
    decode_ids[decode_ids == prompt_row] = -1
    prompt = SimpleNamespace(qsa=SimpleNamespace(request_ids=prompt_ids))
    decode = SimpleNamespace(qsa=SimpleNamespace(request_ids=decode_ids),
        gdn=SimpleNamespace(query_start_loc=torch.arange(batch + 1) * width))
    packing.bind_metadata(prompt, decode)
    packed = torch.zeros(tokens, dtype=torch.int64)
    packing.combine((p.token_ids, inputs.token_ids[packing.decode_indices]), packed)
    live = int(inputs.query_lengths.sum())
    assert packed[:live].tolist() == inputs.token_ids[:live].tolist()
    assert not packing.prompt_valid.any() if prompt_row == -1 else packing.prompt_valid.sum() == length

@pytest.mark.parametrize("speculative", [False, True])
def test_image_validation_precedes_prompt_state_gather(speculative):
    from hyperflare_recipes.recipes.qwen38.mixed_model import DecodeTarget, PreparedMixedRound

    class ForwardComplete(Exception):
        pass

    status = torch.tensor([0])
    errors = torch.tensor([1])
    packing = SimpleNamespace(prompt=object(), decode=object())
    observed = []

    def validate(value):
        assert value is packing
        status.fill_(1)
        return errors

    def begin(value):
        assert value is packing.prompt
        observed.append(status.item())
        return "prompt-state"

    def combine(value, prompt, decode):
        assert value is packing and prompt == "prompt-state"
        return SimpleNamespace()

    class Forward:
        embedding_injection = SimpleNamespace(validate_runtime=validate)
        state = SimpleNamespace(prompt=SimpleNamespace(begin_runtime=begin),
                                decode=SimpleNamespace(begin_runtime=lambda _: "decode-state"),
                                combine_runtime=combine)

        def __call__(self, runtime):
            assert runtime.injection_errors == (errors, packing)
            raise ForwardComplete

    forward = Forward()
    with pytest.raises(ForwardComplete):
        if speculative:
            DecodeTarget(None, forward, None)("decode-state", packing)
        else:
            round_ = PreparedMixedRound.__new__(PreparedMixedRound)
            round_.owner = SimpleNamespace()
            round_.packing = SimpleNamespace(runtime=lambda: packing)
            round_.absorb = None
            round_.enabled = False
            round_.prompt_state = forward.state.prompt
            round_.decoder = forward
            round_()
    assert observed == [1]


@pytest.mark.parametrize("drafting", [False, True])
def test_residual_checkpoint_follows_the_target_residual_region(drafting, monkeypatch):
    """The checkpoint feeds the MTP draft: an MTP layout compiles it, the DFlash layout has no region for it."""
    from hyperflare_recipes.recipes.qwen38 import decoder_state
    from hyperflare_recipes.recipes.qwen38.state import HybridStateLayout

    # The DFlash2 row: seven speculative histories and five draft windows, no MTP regions.
    dflash = HybridStateLayout.build(speculative_tokens=7, world_size=1, mtp=False, draft_windows=(5, 2048, 8, 128))
    compiled = []
    monkeypatch.setattr(decoder_state, "compile_kernel", lambda kernel, args, grid: compiled.append(kernel) or kernel)
    for layout, expected in ((HybridStateLayout.build(speculative_tokens=7), True),
                             (HybridStateLayout.build(), False), (dflash, False)):
        pool = SimpleNamespace(layout=layout, region=lambda name: torch.zeros((2, 4)))
        state = PreparedDecoderState.__new__(PreparedDecoderState)
        state.pool, state.maintain_draft_state, state.rows = pool, drafting, 1
        state.requests = SimpleNamespace(capacity=2)
        state.inputs = SimpleNamespace(row_slot_ids=None, request_state_rows=None)
        state.qsa, state.gdn = SimpleNamespace(rope_positions=None), SimpleNamespace(query_start_loc=None)
        state.token_state = SimpleNamespace(active=None)
        state._residual = None
        state.prepare_residual(torch.zeros(1))
        assert (state._residual is not None) == (drafting and expected)
    assert layout.speculative_tokens == 7 and compiled == ([decoder_state._residual_checkpoint] if drafting else [])


@pytest.mark.parametrize("prompt_row", [-1, 1])
def test_packed_features_are_gathered_per_role(prompt_row):
    """The packed forward writes one tapped-feature buffer; finish() splits it the way hidden and residual split."""
    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from hyperflare_recipes.recipes.qwen38.mixed_state import MixedScratch, PreparedMixedState
    from hyperflare_recipes.recipes.qwen38.ple import PLEMetadata

    batch, width, prefill, length, feature_width = 4, 3, 16, 5, 8
    tokens = prefill + (batch - 1) * width
    inputs = DecoderInputs.allocate("cpu", context=256, tokens=tokens, capacity=batch)
    p, d = role_inputs(inputs, prefill), role_inputs(inputs, batch * width)
    packing = MixedPacking(inputs, p, d, batch, width, prefill)
    scratch = MixedScratch.allocate(prefill, batch * width, "cpu", world_size=1)

    def role(n, rows):
        gdn = DeltaMetadata.allocate(rows, "cpu")
        ple = PLEMetadata(torch.zeros(n, dtype=torch.int64), gdn.query_start_loc, torch.zeros((rows, 2), dtype=torch.int64),
                          gdn.convolution_slots, gdn.fresh, gdn.accepted_tokens, gdn.num_seqs, gdn.num_tokens)
        return SimpleNamespace(tokens=n, gdn=gdn, ple=ple, requests=None, pool=None, inputs=inputs,
                               prepare_hidden=lambda *a: None, prepare_residual=lambda *a: None, finish=lambda: None)

    prompt, decode = role(prefill, 1), role(batch * width, batch)
    features = torch.arange(tokens, dtype=torch.bfloat16)[:, None].expand(-1, feature_width).contiguous()
    prompt_features = torch.full((prefill, feature_width), -1, dtype=torch.bfloat16)
    decode_features = torch.full((batch * width, feature_width), -1, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="packed buffer and both role buffers"):
        PreparedMixedState(packing, prompt, decode, scratch, prompt_residual=scratch.prompt_residual,
                           decode_residual=scratch.decode_residual, features=features)
    state = PreparedMixedState(packing, prompt, decode, scratch, prompt_residual=scratch.prompt_residual,
        decode_residual=scratch.decode_residual, features=features, prompt_features=prompt_features,
        decode_features=decode_features)
    state.prepare_hidden(torch.zeros((tokens, 2560), dtype=torch.bfloat16), torch.zeros((batch * width + 1, 2560), dtype=torch.bfloat16))
    state.prepare_residual(torch.zeros((tokens, 10240), dtype=torch.bfloat16))
    inputs.live_rows.fill_(batch)
    inputs.prefill_row.fill_(prompt_row)
    inputs.row_slot_ids.copy_(torch.tensor([2, 0, 3, 1]))
    inputs.query_lengths.fill_(width)
    if prompt_row >= 0:
        inputs.query_lengths[prompt_row] = length
    packing.upload_roles()
    prompt_ids = torch.full((prefill,), -1)
    if prompt_row >= 0:
        prompt_ids[:length] = 0
    decode_ids = torch.arange(batch).repeat_interleave(width)
    decode_ids[decode_ids == prompt_row] = -1
    packing.bind_metadata(SimpleNamespace(qsa=SimpleNamespace(request_ids=prompt_ids)),
        SimpleNamespace(qsa=SimpleNamespace(request_ids=decode_ids),
                        gdn=SimpleNamespace(query_start_loc=torch.arange(batch + 1) * width)))
    state.finish()
    lengths = inputs.query_lengths.tolist()
    starts = [sum(lengths[:r]) for r in range(batch)]
    expected_prompt = torch.zeros_like(prompt_features)
    if prompt_row >= 0:
        expected_prompt[:length] = features[starts[prompt_row]:starts[prompt_row] + length]
    expected_decode = torch.zeros_like(decode_features)
    for row in range(batch):
        if row != prompt_row:
            expected_decode[row * width:(row + 1) * width] = features[starts[row]:starts[row] + width]
    torch.testing.assert_close(prompt_features, expected_prompt, rtol=0, atol=0)
    torch.testing.assert_close(decode_features, expected_decode, rtol=0, atol=0)
    assert PreparedMixedState(packing, prompt, decode, scratch, prompt_residual=scratch.prompt_residual,
                              decode_residual=scratch.decode_residual).features is None


def _mixed_round(monkeypatch, *, taps):
    """A mixed round on CPU with its Triton-backed pieces stubbed: what it allocates and hands each half."""
    from ignition.components.completion import CompletionOutputs
    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from ignition.preparation.scratch import GraphBufferPool
    from hyperflare_recipes.recipes.qwen38 import mixed_model
    from hyperflare_recipes.recipes.qwen38.decoder import DecoderScratch
    from hyperflare_recipes.recipes.qwen38.mixed_state import MixedScratch
    from hyperflare_recipes.recipes.qwen38.ple import PLEMetadata

    batch, width, prefill = 2, 3, 16
    tokens = prefill + (batch - 1) * width
    seen = SimpleNamespace(decoders=[], halves=[])

    class State:
        def __init__(self, inputs, requests, pool, *, tokens, rows, mode, maintain_draft_state):
            self.inputs, self.requests, self.pool, self.tokens, self.rows, self.mode = inputs, requests, pool, tokens, rows, mode
            self.gdn = DeltaMetadata.allocate(rows, "cpu")
            self.ple = PLEMetadata(torch.zeros(tokens, dtype=torch.int64), self.gdn.query_start_loc,
                torch.zeros((rows, 2), dtype=torch.int64), self.gdn.convolution_slots, self.gdn.fresh,
                self.gdn.accepted_tokens, self.gdn.num_seqs, self.gdn.num_tokens)

    class Decoder:
        def __init__(self, weights, scratch, state, *args, **kwargs):
            self.scratch, self.state, self.kwargs = scratch, state, kwargs
            seen.decoders.append(self)

    class Sampler:
        def __init__(self, *args, **kwargs):
            pass

        def prepare(self, *args, **kwargs):
            pass

        prepare_broadcast = prepare

    class Half:
        def __init__(self, owner, *args, **kwargs):
            self.owner, self.args, self.kwargs = owner, args, kwargs
            seen.halves.append(self)
            factory = kwargs.get("decoder_factory")
            if factory is None:
                args[0].residual_output = kwargs["residual_output"]
            else:
                b, w = args[:2]
                extra = {}
                if getattr(owner, "feature_taps", ()):
                    extra = dict(feature_taps=owner.feature_taps, auxiliary=owner.auxiliary(b * w, kwargs["buffers"]))
                self.decoder = factory(owner.weights, owner.scratch.rows(b * w, b * w), State(owner.inputs, None, None,
                    tokens=b * w, rows=b, mode="decode", maintain_draft_state=False), None, None, None, None, None, None,
                    None, session=None, name="round.target", max_cache_pages=None,
                    residual_output=kwargs["residual_output"], verification=True, **extra, **owner.collectives)

        def prepare(self):
            pass

    monkeypatch.setattr(mixed_model, "PreparedDecoderState", State)
    monkeypatch.setattr(mixed_model, "PreparedDecoder", Decoder)
    monkeypatch.setattr(mixed_model, "PreparedSampling", Sampler)
    monkeypatch.setattr(mixed_model, "MixedEmbeddingInjection", lambda *args: None)
    sampling_pool, decoder_pool = GraphBufferPool("cpu", chunk_bytes=1 << 20), GraphBufferPool("cpu", chunk_bytes=1 << 20)
    owner = SimpleNamespace(weights=None, inputs=DecoderInputs.allocate("cpu", context=256, tokens=tokens, capacity=batch),
        requests=None, pool=None, scratch=DecoderScratch.allocate(tokens, "cpu", sample_rows=batch * width + 1,
                                                                   buffers=decoder_pool.cursor()),
        completion=CompletionOutputs.allocate((2, batch, 24), device="cpu"), session=None, owners=[],
        collectives=dict(vocabulary_runtime=None, coordinator=None), sampling_workspace=None, frame=None, sequence=None,
        cursor=sampling_pool.cursor, auxiliary=lambda n, buffers: buffers.zeros((n, 2 * 2560), torch.bfloat16))
    if taps:
        owner.feature_taps = (5, 15)
    scratch = MixedScratch.allocate(prefill, batch * width, "cpu", world_size=1)
    round = mixed_model.PreparedMixedRound(owner, batch, width, prefill, "mixed", scratch=scratch, features=None,
                                           enabled=True, absorption=Half, speculative_round=Half)
    return round, seen, owner, scratch, sampling_pool


def test_mixed_round_feature_buffers_come_from_one_drafter_cursor(monkeypatch):
    from ignition.preparation.disposable import storage_ranges

    round, seen, owner, scratch, sampling_pool = _mixed_round(monkeypatch, taps=True)
    prompt, decode = seen.halves
    assert prompt.kwargs["buffers"] is decode.kwargs["buffers"] and prompt.kwargs["buffers"].pool is sampling_pool
    assert round.prompt_decoder.auxiliary is round.prompt_features and round.prompt_features.shape == (16, 5120)
    (decoder,), = (seen.decoders,)
    # The packed decoder keeps b*w+1 sample rows the role states gather into, so it is not built in
    # verification mode (which aliases sample rows to hidden rows) and brings no sampler of its own.
    assert decoder.kwargs["verification"] is False and decoder.kwargs["sampler"] is False
    assert decoder.scratch.sample_hidden.shape[0] == 2 * 3 + 1 < decoder.scratch.hidden.shape[0]
    assert decoder.kwargs["feature_taps"] == (5, 15) and decoder.kwargs["auxiliary"] is round.features
    assert round.features.shape == (round.packing.tokens, 5120) and decoder.state.decode_features.shape == (6, 5120)
    assert decoder.state.features is round.features and decoder.state.prompt_features is round.prompt_features

    def overlaps(a, b):
        return any(x < y + n and y < x + m for x, m in a for y, n in b)

    features = storage_ranges([round.features, round.prompt_features, decoder.state.decode_features])
    assert not overlaps(features, storage_ranges([owner.scratch])) and not overlaps(features, storage_ranges([scratch]))
    assert overlaps(features, storage_ranges(sampling_pool.chunks))


def test_mixed_round_without_taps_keeps_the_mtp_call_shape(monkeypatch):
    import inspect
    from hyperflare_recipes.recipes.qwen38.mixed_model import PreparedMixedRound
    from hyperflare_recipes.recipes.qwen38.speculative_model import PreparedPrefillAbsorption, PreparedSpeculativeRound

    parameters = inspect.signature(PreparedMixedRound).parameters
    assert parameters["absorption"].default is PreparedPrefillAbsorption
    assert parameters["speculative_round"].default is PreparedSpeculativeRound
    round, seen, owner, scratch, sampling_pool = _mixed_round(monkeypatch, taps=False)
    prompt, decode = seen.halves
    assert round.features is None and round.prompt_features is None and sampling_pool.chunks == {}
    assert prompt.args == (round.prompt_decoder, "mixed.prompt") and set(prompt.kwargs) == {"residual_output"}
    assert decode.args == (2, 3, "mixed") and set(decode.kwargs) == {"decoder_factory", "residual_output"}
    (decoder,), = (seen.decoders,)
    assert decoder.kwargs["verification"] is False and decoder.kwargs["sampler"] is False
    assert "auxiliary" not in decoder.kwargs and "feature_taps" not in decoder.kwargs
    assert decoder.state.features is None
