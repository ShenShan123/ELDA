"""Compute-only preflight; model discarded before formal training."""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

import elda_p1_capacity as core
from audit_frozen import HERE, read, sha, write

OUT = HERE / 'run_20261028_tiny_capacity_gpu'
CACHE = HERE / 'run_20261027_p1_capacity_gpu/small/tokens.pt'


def config():
    return LlamaConfig(vocab_size=32994, hidden_size=6, intermediate_size=472,
                       num_hidden_layers=2, num_attention_heads=1, num_key_value_heads=1,
                       max_position_embeddings=24576, rms_norm_eps=1e-5, attention_dropout=0.,
                       bos_token_id=0, eos_token_id=1, pad_token_id=2,
                       tie_word_embeddings=False, attn_implementation='sdpa')


def main():
    OUT.mkdir(exist_ok=True)
    assert torch.cuda.is_available()
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.30, 0)
    free, total = torch.cuda.mem_get_info()
    assert free >= 14 * 2**30, 'Insufficient free memory; no attempt made'
    torch.manual_seed(20261027); torch.cuda.manual_seed_all(20261027)
    data = torch.load(CACHE, map_location='cpu', weights_only=False, mmap=True)
    model = LlamaForCausalLM(config()).cuda()
    count = sum(p.numel() for p in model.parameters()); assert count == 413238
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-5, betas=(.9, .95), weight_decay=.1)
    torch.cuda.reset_peak_memory_stats()
    results = []
    # Fixed first3 optimizer batches plus longest cached sequence; no outcomes
    # enter the formal checkpoint or data/architecture selection.
    for step in range(3):
        torch.cuda.synchronize(); started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True); targets = 0
        for sequence in data['train'][step*8:(step+1)*8]:
            model.train()
            if len(sequence) >= 16384:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            else:
                model.gradient_checkpointing_disable()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = core.loss_for_sequence(model, sequence.cuda(), True)
            assert torch.isfinite(loss)
            (loss/8).backward(); targets += len(sequence)-1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
        torch.cuda.synchronize()
        row = {'optimizer_batch': step, 'seconds': time.perf_counter()-started, 'target_tokens': targets}
        results.append(row); print(row, flush=True)
    sequence = max(data['train'], key=len)
    optimizer.zero_grad(set_to_none=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    torch.cuda.synchronize(); started = time.perf_counter()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = core.loss_for_sequence(model, sequence.cuda(), True)
    assert torch.isfinite(loss); loss.backward(); torch.cuda.synchronize()
    long = {'tokens': len(sequence), 'forward_backward_seconds': time.perf_counter()-started, 'finite_loss_gradient': all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters())}
    assert long['finite_loss_gradient']
    model.eval(); model.gradient_checkpointing_disable()
    torch.cuda.synchronize(); started = time.perf_counter()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for sequence in data['val'][:16]:
            loss = core.loss_for_sequence(model, sequence.cuda())
            assert torch.isfinite(loss)
    torch.cuda.synchronize(); validation = time.perf_counter()-started
    per_update = float(np.mean([r['seconds'] for r in results[1:]]))
    estimate = (per_update*6000 + validation*16*25)/3600
    props = torch.cuda.get_device_properties(0)
    report = {'passed': True, 'created_utc': core.stamp(), 'parameter_count': count,
              'GPU_uuid': str(props.uuid), 'GPU_name': props.name, 'shared_GPU': True,
              'training_batches': results, 'long_sequence': long, 'validation16_seconds': validation,
              'rough_training6000_plus25validations_hours': estimate,
              'peak_allocated_GiB': torch.cuda.max_memory_allocated()/2**30,
              'peak_reserved_GiB': torch.cuda.max_memory_reserved()/2**30,
              'training_affinity': sorted(os.sched_getaffinity(0))[:4],
              'config': config().to_dict(), 'script_sha256': sha(Path(__file__)),
              'formal_model_discarded_and_reinitialized': True,
              'scope': '3batch throughput estimate on shared GPU, not convergence or generation-time guarantee; no generator samples or quality-based selection'}
    write(OUT / 'preflight.json', report); print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
