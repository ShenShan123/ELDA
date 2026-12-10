"""Revisit unresolved frozen candidates without changing original datasets."""
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from audit_frozen import HERE, sha, write
from stitch_sta_pilot import LIBERTY, library_cells, read_module

OUT = HERE / 'run_20261028_pool103_feasibility'


def main():
    OUT.mkdir(exist_ok=True)
    source = HERE / 'pilot_fullpool_v3/FrequencySampler/pool_manifest.jsonl'
    rows = [json.loads(s) for s in source.read_text().splitlines()]
    pending = [r for r in rows if r.get('eligibility_unknown')]
    write(OUT / 'protocol.json', {
        'source_sha256': sha(source), 'liberty_sha256': sha(LIBERTY),
        'script_sha256': sha(Path(__file__)), 'read_timeout_seconds': 5,
        'rule': 'Original combinational Liberty cells and at least4 PI/PO; revisit all unresolved files; no labels or predictor outcomes used.',
        'unknown_count': len(pending), 'original_confirmed_eligible': sum(r['eligible'] for r in rows),
        'original_datasets_unchanged': True,
    })
    known, seq = library_cells(LIBERTY)

    def check(row):
        result = {'attempt': row['attempt'], 'path': row['path'], 'eligible': False}
        try:
            module = read_module(row['path'], known, seq, read_timeout=5)
            if min(len(module['inputs']), len(module['outputs'])) < 4:
                raise ValueError('insufficient_bridge_ports')
            result.update(eligible=True, reason='', sha256=module['sha256'], cell_count=module['instances'])
        except subprocess.TimeoutExpired:
            result.update(reason='artifact_read_timeout', eligibility_unknown=True)
        except (ValueError, OSError, subprocess.CalledProcessError) as error:
            result['reason'] = str(error)
        return result

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(check, pending))
    original = sum(r['eligible'] for r in rows)
    added = sum(r['eligible'] for r in results)
    write(OUT / 'rechecked_candidates.json', results)
    summary = {
        'rechecked': len(results), 'original_confirmed': original,
        'newly_confirmed': added, 'total_confirmed': original + added,
        'remaining_unknown': sum(r.get('eligibility_unknown', False) for r in results),
        'recheck_reasons': dict(Counter(r['reason'] for r in results)),
        'target': 103, 'enough_confirmed': original + added >= 103,
        'original_pool_manifest_sha256_unchanged': sha(source) == json.loads((OUT / 'protocol.json').read_text())['source_sha256'],
    }
    write(OUT / 'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
