"""Check new free-generation bookkeeping and actual exported-netlist validity."""
from pathlib import Path
import json
import re
import subprocess

import fresh_generation_profile as study


def run():
    study.configure()
    protocol = study.check()
    root = study.ROOT
    reports = []
    for i, seed in enumerate(study.SEEDS):
        folder = root/f'requests/request_{i:03d}'
        row = study.gpu.read(folder/'report.json')
        assert row['seed'] == seed and row['attempt'] == i
        assert row['checkpoint_sha256'] == protocol['sources_sha256'][str(study.gpu.core.WEIGHTS)]
        assert row['generated_tokens'] == row['sequence_length']-1
        assert row['generation_seconds'] > 0
        assert row['GPU_peak_allocated_bytes'] >= row['GPU_baseline_allocated_bytes']
        assert row['GPU_peak_reserved_bytes'] >= row['GPU_peak_allocated_bytes']
        assert row['CPU_generation_sampled_peak_RSS_bytes'] >= row['CPU_generation_baseline_RSS_bytes']
        assert row['model_forward_calls'] == row['generated_tokens'] or not row['native_complete']
        native_log = folder/'yosys_flow.log'
        if native_log.exists():
            counts = re.findall(r'Found and reported (\d+) problems\.', native_log.read_text())
            assert counts and all(int(v)==0 for v in counts), 'Check warnings must not be masked by tool exit0'
        receipt = None
        if row['strict_pass']:
            dest = folder/'independent_netlist_check'
            dest.mkdir(exist_ok=True)
            script = dest/'check.ys'
            script.write_text('\n'.join([
                f'read_liberty -lib {study.gpu.core.pilot.LIB}',
                f'read_verilog {folder}/candidate.verify_only.v',
                'hierarchy -check -top elda_resource_followup',
                f'write_json {dest}/physical.json',
                'proc', 'check -assert', 'synth -top elda_resource_followup', 'check -assert',
            ])+'\n')
            command = ['/opt/OpenROAD/oss-cad-suite/bin/yosys', '-Q', '-T', '-s', str(script)]
            process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                timeout=120, env={'PATH':'/opt/OpenROAD/oss-cad-suite/bin:/usr/bin:/bin','LANG':'C.UTF-8'})
            (dest/'check.log').write_text(process.stdout)
            assert process.returncode == 0, 'Independent assert flow failed'
            counts = re.findall(r'Found and reported (\d+) problems\.', process.stdout)
            assert counts and all(int(v)==0 for v in counts)
            payload = study.gpu.read(dest/'physical.json')
            cells = payload['modules']['elda_resource_followup']['cells']
            assert len(cells) == row['cell_count']
            receipt = {'returncode':process.returncode, 'physical_cells':len(cells),
                'zero_problems_every_check':True, 'log_sha256':study.gpu.sha(dest/'check.log')}
        reports.append({'request':i, 'seed':seed, 'strict_pass':row['strict_pass'],
            'independent_assert_check':receipt, 'report_sha256':study.gpu.sha(folder/'report.json'),
            'tokens_sha256':study.gpu.sha(folder/'tokens.pt')})
    # Tokenizer audit and all summary values are recomputed without a GPU.
    study.summarize()
    review = {'passed':True, 'source_hashes_unchanged':True, 'all_three_fixed_requests_retained':True,
        'new_SOS_only_free_generation':True, 'actual_exported_netlist_assert_flow_checked':True,
        'generation_memory_not_CSM_only':True, 'shared_device_latency':True, 'requests':reports,
        'reviewer_source_sha256':study.gpu.sha(Path(__file__)),
        'artifact_sha256':{name:study.gpu.sha(root/name) for name in ('per_request.csv','summary.json','all_requests.json','AUDIT.json')}}
    study.gpu.write(root/'INDEPENDENT_REVIEW.json',review)
    print(json.dumps({'passed':True,'requests':len(reports)}))


if __name__ == '__main__':run()
