"""Parameter-efficient vocabulary matrices for the follow-up tiny study.

This is an explicit architectural adaptation, not an unchanged Llama shrink.
The original tokenizer, circuit representation and decoder constraints remain.
"""
import math

import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

RANK = 8


def config():
    return LlamaConfig(vocab_size=32994, hidden_size=64, intermediate_size=300,
                       num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                       max_position_embeddings=24576, rms_norm_eps=1e-5,
                       attention_dropout=0., bos_token_id=0, eos_token_id=1,
                       pad_token_id=2, tie_word_embeddings=False,
                       attn_implementation='sdpa')


class ProjectedEmbedding(nn.Module):
    def __init__(self, tokens, hidden):
        super().__init__()
        self.tokens = tokens
        self.projection = nn.Linear(RANK, hidden, bias=False)
        self.num_embeddings = tokens.num_embeddings
        self.embedding_dim = hidden
        self.padding_idx = tokens.padding_idx
        nn.init.normal_(self.projection.weight, std=1/math.sqrt(RANK))

    @property
    def weight(self):
        return self.tokens.weight

    def forward(self, input_ids):
        return self.projection(self.tokens(input_ids))


class ProjectedHead(nn.Module):
    def __init__(self, tokens, hidden):
        super().__init__()
        self.tokens = tokens  # The same physical rank8 token matrix as input.
        self.projection = nn.Linear(hidden, RANK, bias=False)
        nn.init.normal_(self.projection.weight, std=1/math.sqrt(RANK))

    @property
    def weight(self):
        return self.tokens.weight

    def forward(self, hidden):
        return nn.functional.linear(self.projection(hidden), self.tokens.weight)


def build_model(_config=None):
    c = config() if _config is None else _config
    model = LlamaForCausalLM(c)
    tokens = nn.Embedding(c.vocab_size, RANK, padding_idx=c.pad_token_id)
    nn.init.normal_(tokens.weight, std=.02)
    with torch.no_grad():
        tokens.weight[c.pad_token_id].zero_()
    model.model.embed_tokens = ProjectedEmbedding(tokens, c.hidden_size)
    model.lm_head = ProjectedHead(tokens, c.hidden_size)
    assert sum(p.numel() for p in model.parameters()) == 413264
    assert model.model.embed_tokens.tokens.weight is model.lm_head.tokens.weight
    return model


def allocation(model):
    unique = sum(p.numel() for p in model.parameters())
    vocabulary = model.model.embed_tokens.tokens.weight.numel()
    return {'unique_parameters': unique, 'state_dict_elements': sum(v.numel() for v in model.state_dict().values()),
            'shared_vocabulary_parameters': vocabulary, 'vocabulary_fraction': vocabulary/unique,
            'token_rank': RANK, 'hidden_size': 64, 'FFN_size': 300, 'layers': 2,
            'note': 'Tied rank8 token matrix is counted once; input/output projections are separate. HF tie_word_embeddings=False because custom modules implement physical sharing.'}
