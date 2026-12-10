"""Exactly sized frozen-trace benchmark, distinct from free generation."""
from __future__ import annotations

import gc
from collections import defaultdict
import time

import numpy as np
import torch

import elda_gpu_p1_capacity as g


def run():
    g.bind();g.core.check();g.setup_gpu()
    root=g.PROFILE/'archived_size_replay';root.mkdir(parents=True,exist_ok=True)
    model=g.core.load_full().to(device='cuda',dtype=torch.bfloat16)
    tok,_=g.core.pilot.runtime();protocol=g.read(g.ROOT/'frozen_protocol.json')
    reports=[]
    for req in protocol['profiling']['requests']:
        i=req['request'];source=g.HF/f"attempts/ELDA/attempts/attempt_{req['archive_attempt']:04d}"
        seq=torch.load(source/'tokens.pt',weights_only=True).reshape(-1)
        g.core.status(root,'profiling_fixed_traces',completed=i,planned=30)
        pairs=[]
        for mode in ([False,True] if i%2==0 else [True,False]):
            path=root/f"request_{i:03d}_{'with' if mode else 'without'}_CSM.json"
            if path.exists():r=g.read(path)
            else:
                g.warmup(model,tok);torch.cuda.reset_peak_memory_stats()
                r={**req,'with_CSM':mode,'sequence_length':len(seq),'cells':req['archived_cells'],
                    'trace_sha256':g.sha(source/'tokens.pt'),'success':False,
                    'scope':'Forced frozen trace; not fresh generation, functional validation or native success-rate evidence'}
                try:
                    with g.core.RSSMonitor() as mem:
                        r.update(g.replay(model,seq,mode))
                    r.update(success=True,CPU_sampled_peak_RSS_bytes=mem.peak,
                        GPU_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        GPU_peak_reserved_bytes=torch.cuda.max_memory_reserved())
                except Exception as exc:
                    r.update(error=repr(exc));torch.cuda.empty_cache()
                g.write(path,r)
            reports.append(r);pairs.append(r)
        if all(r['success'] for r in pairs):
            by={r['with_CSM']:r for r in pairs}
            g.write(root/f'paired_{i:03d}.json',{'request':i,'CSM_incremental_seconds':by[True]['seconds']-by[False]['seconds'],
                'CSM_relative_overhead':by[True]['seconds']/by[False]['seconds']-1,
                'trace_tokens_legal':by[True]['legal_trace_tokens']==len(seq)-1})
        print({'fixed_trace_completed':i+1,'archived_cells':req['archived_cells'],'sequence_length':len(seq)},flush=True)
    summaries=[]
    for group in ('small','medium','large'):
        for mode in (False,True):
            rs=[r for r in reports if r['archived_size_stratum']==group and r['with_CSM']==mode]
            row={'archived_size_stratum':group,'with_CSM':mode,'requests':len(rs),'successful':sum(r['success'] for r in rs)}
            for key in ('seconds','cells','sequence_length','GPU_peak_allocated_bytes','GPU_peak_reserved_bytes','CPU_sampled_peak_RSS_bytes'):
                vals=[r[key] for r in rs if r['success'] and r.get(key) is not None]
                for suffix,q in [('min',0),('q25',.25),('median',.5),('q75',.75),('max',1)]:row[key+'_'+suffix]=float(np.quantile(vals,q)) if vals else None
            summaries.append(row)
    g.write(root/'all_requests.json',reports);g.write_csv(root/'summary.csv',summaries)
    g.write(root/'audit.json',{'passed':len(reports)==60,'30_frozen_size_traces_each_replayed_both_modes':len(reports)==60,
        'trace_legality_preflight':g.read(g.ROOT/'archived_size_trace_legality_preflight.json')['passed'],
        'successful_replay_runs':sum(r['success'] for r in reports),
        'not_free_generation_or_new_native_success_trials':True})
    g.core.status(root,'complete',frozen_traces=30,replay_runs=60)


if __name__=='__main__':run()
