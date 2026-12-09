from types import SimpleNamespace

import torch

from elda.models.seq_models import ELDAGrammar, SafeGenerationLogits


def test_safe_generation_dead_end_forces_eos_not_pad():
    tokenizer = SimpleNamespace(eos=1, pad=2)
    processor = SafeGenerationLogits(tokenizer)
    scores = torch.full((1, 8), -float("inf"))

    sanitized = processor(torch.tensor([[0, 7]]), scores)

    assert torch.isfinite(sanitized[0, tokenizer.eos])
    assert not torch.isfinite(sanitized[0, tokenizer.pad])
    assert torch.isfinite(sanitized).sum().item() == 1


def test_exact_topology_lookahead_covers_known_nine_demand_boundary():
    # A candidate selected with ten demands remaining leaves nine residual
    # demands.  The old threshold of eight skipped the joint-cycle search at
    # precisely that boundary and could enter a state with no legal token.
    assert ELDAGrammar.TOPOLOGY_EXACT_TAIL_LIMIT >= 9
