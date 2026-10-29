"""Shared-round history copies: the copy buffers the shared round reads, and the commit's offered-draft bound."""

from types import SimpleNamespace

import pytest
import torch

from tests.components.completion_support import RecordOnlyLogprobs, completion_outputs

from hyperflare_recipes.components.parallel_draft import _resolve_copy_proposals, allocate_copy_buffers
from hyperflare_recipes.components.speculation import PreparedSpeculativeCommit, SpeculativeAcceptance
from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState, RequestAdmission

VOCAB = 32


@pytest.fixture(autouse=True)
def records_only_cpu_commit(monkeypatch):
    # CPU record tests; the logprob reduction has independent CUDA coverage.
    monkeypatch.setattr("hyperflare_recipes.components.speculation.PreparedLogprobs", RecordOnlyLogprobs)


def test_allocated_copy_buffers_are_inert_until_a_copy_is_offered():
    owner = SimpleNamespace(requests=SimpleNamespace(generation=torch.zeros(4, dtype=torch.int64), vocab_size=VOCAB))
    buffers = allocate_copy_buffers(4, "cpu", owner=owner)
    assert buffers["copy_token_ids"].shape == (4, 7) and buffers["copy_token_ids"].eq(-1).all()
    assert buffers["copy_token_count"].dtype == torch.int32 and not buffers["copy_token_count"].any()
    assert buffers["copy_expected_consumed"].eq(-1).all() and buffers["copy_generation"].dtype == torch.int64
    assert (owner.copy_ids, owner.copy_count, owner.copy_expected, owner.copy_generation) == tuple(buffers.values())

    def resolve():
        return _resolve_copy_proposals(owner, torch.ones(4, dtype=torch.bool), torch.arange(4),
                                       torch.zeros(4, dtype=torch.int64), torch.full((4,), 8, dtype=torch.int32), 7)

    active, _ = resolve()
    assert not active.any()
    # A copy offered for slot 1's consumed position becomes that row's leading proposals only.
    owner.copy_ids[1, :2] = torch.tensor([5, 6])
    owner.copy_count[1], owner.copy_expected[1] = 2, 0
    active, tokens = resolve()
    assert active[1].tolist() == [True, True] + [False] * 5 and not active[[0, 2, 3]].any()
    assert tokens[1, :2].tolist() == [5, 6]


@pytest.mark.parametrize("offered,expected", [(2, 0b11), (0, 0), (7, 0b1111111)])
def test_commit_bounds_copy_mask_by_offered_drafts(offered, expected):
    state = DeviceRequestState.allocate("cpu", vocab_size=16)
    state.admit(2, RequestAdmission(generation=7, seed=1, max_new_tokens=20, temperature=1, top_k=0, top_p=1,
        eos_token_ids=()), [1, 2], consumed_tokens=2)
    state.pending_token[2] = 3
    slots, epochs = torch.tensor([2], dtype=torch.int32), torch.tensor([7], dtype=torch.int64)
    live = torch.tensor([1], dtype=torch.int32)
    inputs = torch.arange(3, 11)[None, :].clone()
    acceptance = SpeculativeAcceptance.allocate(1, 8, "cpu")
    acceptance.token_ids[:, :1] = 4
    acceptance.proposed_count.fill_(1)
    acceptance.accepted_drafts.fill_(0)
    acceptance.offered_drafts.fill_(offered)
    acceptance.valid.fill_(True)
    records = torch.full((2, 4, 24), -99, dtype=torch.int64)
    frame, sequence = torch.tensor([1], dtype=torch.int32), torch.tensor([37], dtype=torch.int64)
    commit = PreparedSpeculativeCommit(state, acceptance, inputs, slots, epochs, live, completion_outputs(records),
        frame, sequence, logits=torch.zeros((1, 8, 16)), copy_offered_mask=torch.tensor([0b1111111]))
    commit()
    assert commit.emitted_count.item() == 1
    assert records[1, 2, 9].item() == offered and records[1, 2, 11].item() == expected
