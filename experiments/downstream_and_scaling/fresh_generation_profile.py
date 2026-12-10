"""Three new SOS-only full-ELDA requests, without touching earlier experiments."""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch

import elda_gpu_p1_capacity as gpu

ROOT = gpu.HERE / 'run_20261029_fresh_generation_profile'
OLD_ROOT = gpu.ROOT
N = 3
SEEDS = [2026102900 + i for i in range(N)]


def configure():
    gpu.ROOT = ROOT
    gpu.core.ROOT = ROOT


def freeze():
    ROOT.mkdir(exist_ok=True)
    path = ROOT / 'frozen_protocol.json'
    if path.exists():
        check()
        return
    old = gpu.read(OLD_ROOT / 'frozen_protocol.json')
    assert all(gpu.sha(f) == h for f, h in old['sources_sha256'].items())
    props = torch.cuda.get_device_properties(0)
    assert str(props.uuid) == old['hardware']['GPU_uuid']
    sources = dict(old['sources_sha256'])
    for source in (Path(__file__), OLD_ROOT/'frozen_protocol.json'):
        sources[str(source)] = gpu.sha(source)
    protocol = {
        'created_utc': gpu.core.stamp(),
        'study': 'New free-generation cost measurements; three fixed one-shot SOS-only requests',
        'parent_protocol': str(OLD_ROOT/'frozen_protocol.json'),
        'sources_sha256': sources,
        'hardware': copy.deepcopy(old['hardware']),
        'profiling': {'requests': [{'request': i, 'seed': seed} for i, seed in enumerate(SEEDS)]},
        'generation': {'model': 'Frozen 163944192-parameter full ELDA', 'precision': 'BF16 weights/autocast',
            'batch': 1, 'initial_prefix': 'SOS only', 'top_k': 20, 'top_p': 1.0,
            'temperature': 1.0, 'max_length': 24576, 'timeout_seconds_per_request': 3600,
            'complete_CSM': True, 'use_KV_cache': True, 'no_retry_repair_or_replacement': True,
            'seeds': SEEDS, 'planned_requests': N},
        'measurement': {'method': 'Reuse unchanged prior gpu.generate with profiling/instrument enabled',
            'timing': 'Boundary CUDA synchronization; per-forward CUDA events, host timers; no explicit per-token synchronize',
            'excluded_from_generation_seconds': ['model loading', '256-token warmup', 'export/strict/Yosys audit'],
            'GPU_peaks': 'Per-request reset; includes resident weights/KV/CSM; report allocated and reserved separately',
            'CPU_peak': 'Process RSS sampled every10ms during generation; includes model/runtime, not CSM-only',
            'CSM_host_inclusive': 'May include pending GPU waits; not isolated algorithm overhead; do not add host and CUDA clocks'},
        'selection': 'All three new seeds fixed before any new result; actual output sizes measured, not controlled or selected',
        'limits': ['Shared GPU latency, not exclusive-device throughput',
            'Three requests do not establish scaling complexity or a population success rate',
            'No new generator training; original checkpoint and archives unchanged'],
        'software': {'torch': torch.__version__, 'CUDA': torch.version.cuda,
            'device_name': props.name, 'device_uuid': str(props.uuid)},
        'snapshot_at_freeze': gpu.gpu_snapshot(),
    }
    gpu.write(path, protocol)
    gpu.core.status(ROOT, 'protocol_frozen', planned=N, seeds=SEEDS)


def check():
    protocol = gpu.read(ROOT/'frozen_protocol.json')
    assert protocol['generation']['seeds'] == SEEDS
    assert all(gpu.sha(f) == h for f, h in protocol['sources_sha256'].items()), 'Frozen source changed'
    return protocol


def summarize():
    check()
    rows = [gpu.read(ROOT/f'requests/request_{i:03d}/report.json') for i in range(N)]
    keys = ['attempt', 'seed', 'cell_count', 'source_count', 'demand_count', 'sequence_length',
        'generated_tokens', 'generation_seconds', 'model_forward_GPU_event_seconds',
        'CSM_host_inclusive_seconds', 'CSM_allowed_CPU_seconds', 'CSM_state_update_CPU_seconds',
        'GPU_peak_allocated_GiB', 'GPU_peak_reserved_GiB', 'CPU_sampled_peak_RSS_GiB',
        'native_complete', 'strict_pass', 'yosys_valid', 'failure_stage', 'export_audit_seconds']
    flat = []
    tok, _ = gpu.core.pilot.runtime()
    for i, row in enumerate(rows):
        folder = ROOT/f'requests/request_{i:03d}'
        assert row['seed'] == SEEDS[i] and row['attempt'] == i
        assert row['protocol_sha256'] == gpu.sha(ROOT/'frozen_protocol.json')
        assert row['checkpoint_sha256'] == gpu.sha(gpu.core.WEIGHTS)
        seq = torch.load(folder/'tokens.pt', map_location='cpu', weights_only=True).reshape(-1)
        assert len(seq) == row['sequence_length'] and seq[0].item() == tok.sos
        recomputed = tok.audit_tokens(seq)
        assert gpu.complete(recomputed) == row['native_complete']
        for field in ('cell_count', 'source_count', 'demand_count'):
            if field in recomputed: assert recomputed[field] == row[field]
        assert row['no_retry'] and row['no_repair']
        row['tokens_sha256'] = gpu.sha(folder/'tokens.pt')
        row['report_sha256'] = gpu.sha(folder/'report.json')
        item = {key: row.get(key) for key in keys}
        item['GPU_peak_allocated_GiB'] = row['GPU_peak_allocated_bytes']/2**30
        item['GPU_peak_reserved_GiB'] = row['GPU_peak_reserved_bytes']/2**30
        item['CPU_sampled_peak_RSS_GiB'] = row['CPU_generation_sampled_peak_RSS_bytes']/2**30
        flat.append(item)
    gpu.write(ROOT/'all_requests.json', rows)
    gpu.write_csv(ROOT/'per_request.csv', flat)
    summary = {'requests': N, 'native_complete': sum(r['native_complete'] for r in rows),
        'strict_pass': sum(r['strict_pass'] for r in rows), 'yosys_valid': sum(r['yosys_valid'] for r in rows),
        'scope': 'New SOS-only free generation; actual sizes not prescribed; shared A100; no forced trace replay',
        'statistics': {}}
    for key in ('generation_seconds', 'cell_count', 'sequence_length', 'GPU_peak_allocated_GiB',
                'GPU_peak_reserved_GiB', 'CPU_sampled_peak_RSS_GiB'):
        values = [r[key] for r in flat if r.get(key) is not None]
        summary['statistics'][key] = {'min': min(values), 'median': statistics.median(values), 'max': max(values)} if values else None
    gpu.write(ROOT/'summary.json', summary)
    gpu.write(ROOT/'AUDIT.json', {'passed': True, 'three_fixed_seeds_all_retained': True,
        'tokens_reparsed_and_metrics_recomputed': True, 'source_and_checkpoint_hashes_unchanged': True,
        'no_original_artifacts_overwritten': True, 'new_free_generation_not_forced_replay': True,
        'scope': 'Provenance/bookkeeping audit; not an assertion that every attempt is valid'})
    gpu.core.status(ROOT, 'complete', **{k: summary[k] for k in ('requests','strict_pass','yosys_valid')})
    print(json.dumps(summary), flush=True)


def run():
    configure()
    check()
    gpu.setup_gpu()
    model = gpu.core.load_full().to(device='cuda', dtype=torch.bfloat16)
    assert sum(p.numel() for p in model.parameters()) == 163944192
    for i in range(N):
        folder = ROOT/f'requests/request_{i:03d}'
        # Never resample a started request; interrupted requests require explicit review.
        if (folder/'report.json').exists(): continue
        marker = folder/'STARTED.json'
        assert not marker.exists(), 'Interrupted request retained; no automatic retry'
        folder.mkdir(parents=True, exist_ok=True)
        gpu.write(marker, {'utc': gpu.core.stamp(), 'seed': SEEDS[i]})
        gpu.core.status(ROOT, 'generating', request=i, completed=i, planned=N)
        seq, row = gpu.generate(model, i, folder, profiling=True, instrument=True)
        del seq, row
        gc.collect()
        torch.cuda.empty_cache()
    summarize()


def launch():
    freeze()
    assert not (ROOT/'JOB.json').exists(), 'Already launched; inspect existing status'
    with (ROOT/'pipeline.log').open('a') as log:
        child = subprocess.Popen([sys.executable, '-u', str(Path(__file__)), 'run'],
            cwd=str(gpu.HERE.parents[2]), env=os.environ.copy(), start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    job = {'utc': gpu.core.stamp(), 'pid': child.pid, 'planned': N,
        'protocol_sha256': gpu.sha(ROOT/'frozen_protocol.json'), 'log': str(ROOT/'pipeline.log')}
    gpu.write(ROOT/'JOB.json', job)
    print(json.dumps(job), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['launch', 'run', 'summarize'])
    args = parser.parse_args()
    if args.action == 'run':
        try: run()
        except Exception as error:
            gpu.core.status(ROOT, 'failed', error=repr(error), no_automatic_retry=True)
            raise
    else: globals()[args.action]()
