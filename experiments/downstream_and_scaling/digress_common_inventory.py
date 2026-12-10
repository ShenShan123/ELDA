"""Extend the audited common cell-inventory comparison to frozen DiGress."""
import ast
import json
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from audit_frozen import HERE, HF, read, sha, w1, write, write_csv
from correct_evaluation_views import RAW, NATIVE, kernel_mean
from g2pt_common_inventory import inventory, rows, sigma, gaussian, SMALL, CAL

OUT = HERE / 'run_20261028_digress_common_inventory'
PREVIOUS = HERE / 'run_20261028_g2pt_common_inventory'
WORK = HERE.parents[2]
CKPT = WORK / 'eda_synthesis_baselines/results/digress/phase9_full_optional_e20/logs/hydra_full_optional_e20/checkpoints/phase9_digress_full_optional_e20/epoch=12.ckpt'
MAPPING = WORK / 'data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD/mapping_v61.txt'
GENERATED = RAW / 'generated_digress_full.jsonl'


def main():
    started = time.monotonic()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    assert read(PREVIOUS / 'audit.json')['passed']
    previous = read(PREVIOUS / 'frozen_protocol.json')
    sources = [Path(__file__), HERE / 'g2pt_common_inventory.py', HERE / 'correct_evaluation_views.py',
               GENERATED, CKPT, MAPPING, CAL, PREVIOUS / 'audit.json', PREVIOUS / 'frozen_protocol.json',
               RAW / 'reference_dedup11392.jsonl', RAW / 'train_source_clean_graph_profiles.jsonl',
               NATIVE / 'native_v61_reference_rows_dedup11390.jsonl']
    for base in (HF / 'attempts/ELDA', SMALL):
        sources.extend(base / f'attempts/attempt_{i:04d}/payload.json' for i in range(256))
    hashes = {str(p): sha(p) for p in sources}
    # Reuse the earlier raw/native and payload/decoded inventory audit only for
    # files whose exact frozen hashes still match that passed study.
    for p, value in hashes.items():
        if p in previous['sources_sha256']:
            assert previous['sources_sha256'][p] == value
    protocol = {
        'methods': ['ELDA', 'ELDA_small', 'DiGress'], 'attempts_each': 256,
        'observable': '139-dimensional cell-type inventory; omit net139/boundary140; no edges, endpoint inference or repair',
        'metrics': ['cell_count_W1', 'type_counts_MMD2', 'type_proportions_MMD2', 'pooled_cell_type_TV', 'distinct_type_count_W1', 'type_entropy_W1_nats'],
        'calibration': 'Original256 training objects, median positive pair squared distance; separate counts/proportions; shared across methods',
        'reference': '11390 exact same-object raw/native inventory vectors, equality rechecked',
        'population': 'First256 attempts; report all typed-complete and first common typed-complete prefix, preserve all coverage failures',
        'uncertainty': '5000 independent output-bootstrap replicates, seed20261028, marginal95%; fixed model/reference/kernel; exploratory, not multiplicity adjusted',
        'limitations': ['Not capacity matched:13.43M small versus~0.413M DiGress', 'Cell composition only, no topology or functional/PPA inference', 'Training histories/exposure unmatched; cannot quantify fraction of discrepancy caused by capacity', 'Follow-up after earlier comparison results, not independent confirmation'],
        'source_sha256': hashes,
    }
    assert not (OUT / 'frozen_protocol.json').exists(), 'Keep each completed scientific run immutable'
    write(OUT / 'frozen_protocol.json', protocol)
    ckpt = torch.load(CKPT, map_location='cpu', weights_only=False)
    count = sum(v.numel() for k, v in ckpt['state_dict'].items() if k.startswith('model.'))
    assert count == 413234
    write(OUT / 'parameter_audit.json', {'DiGress_network_state_elements': count, 'DiGress_checkpoint_epoch': ckpt['epoch'], 'DiGress_checkpoint_global_step': ckpt['global_step'], 'DiGress_model_config': OmegaConf.to_container(ckpt['hyper_parameters']['cfg']['model'], resolve=True), 'ELDA_small_parameters': 13427680, 'ELDA_full_reported_parameters': 163940000, 'capacity_matched': False, 'note': 'Count the model.* network tensors, excluding diffusion schedules and metric state. Capacity discrepancy attribution is not identified.'})
    del ckpt
    raw = {r['path']: inventory(r['feature']) for r in rows(RAW / 'reference_dedup11392.jsonl')}
    native = rows(NATIVE / 'native_v61_reference_rows_dedup11390.jsonl')
    assert len(raw) == len(native) == 11390
    assert set(raw) == {r['path'] for r in native}
    assert all(np.array_equal(raw[r['path']], inventory(r['feature'])) for r in native)
    reference = np.stack([raw[r['path']] for r in native])
    wanted = set(read(CAL)['training_objects']); training = []
    for r in rows(RAW / 'train_source_clean_graph_profiles.jsonl'):
        if r['path'] in wanted:
            training.append(inventory(r['feature']))
    assert len(training) == 256 and not wanted.intersection(raw)
    training = np.stack(training)
    calibration = {'counts': sigma(training), 'proportions': sigma(training / training.sum(1, keepdims=True))}
    write(OUT / 'calibration.json', calibration)
    mapping_node = next(n for n in ast.parse(MAPPING.read_text()).body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'COMPLETE_CELL_TYPE_MAPPING' for t in n.targets))
    mapping = ast.literal_eval(mapping_node.value)
    vectors = {}; coverage = []
    for method, base in [('ELDA', HF / 'attempts/ELDA'), ('ELDA_small', SMALL), ('DiGress', None)]:
        values = []
        candidates = rows(GENERATED)[:256] if method == 'DiGress' else range(256)
        assert len(candidates) == 256
        for i, candidate in enumerate(candidates):
            row = {'method': method, 'attempt': i, 'typed_complete': False, 'reason': ''}
            try:
                if method == 'DiGress':
                    if candidate.get('error'):
                        raise ValueError(candidate['error'])
                    v = inventory(candidate['feature'])
                else:
                    payload = read(base / f'attempts/attempt_{i:04d}/payload.json')
                    labels = [mapping[c['cell_type']] for c in payload['cells']]
                    v = inventory({'labels': labels, 'node_count': len(labels)})
                values.append(v); row['typed_complete'] = True
            except ValueError as exc:
                row['reason'] = str(exc)
            coverage.append(row)
        vectors[method] = np.stack(values)
    common = min(len(v) for v in vectors.values())
    props = reference / reference.sum(1, keepdims=True)
    references = {'counts': reference, 'proportions': props}
    entropy = -(props * np.log(np.maximum(props, 1e-300))).sum(1)
    reference_kernels = {k: kernel_mean(v, v, calibration[k]) for k, v in references.items()}
    rng = np.random.default_rng(20261028); summaries = []; draws = {}
    for population in ('all_typed_complete', 'equal_typed_complete_n'):
        for method, all_vectors in vectors.items():
            v = all_vectors if population == 'all_typed_complete' else all_vectors[:common]
            p = v / v.sum(1, keepdims=True)
            row = {'method': method, 'population': population, 'attempts': 256, 'typed_complete': len(all_vectors), 'distribution_n': len(v),
                   'cell_count_W1': w1(reference.sum(1).tolist(), v.sum(1).tolist()),
                   'pooled_cell_type_TV': float(abs(v.sum(0)/v.sum() - reference.sum(0)/reference.sum()).sum()/2),
                   'distinct_type_count_W1': w1((reference > 0).sum(1).tolist(), (v > 0).sum(1).tolist()),
                   'type_entropy_W1_nats': w1(entropy.tolist(), (-(p*np.log(np.maximum(p, 1e-300))).sum(1)).tolist())}
            for kind, values in [('counts', v), ('proportions', p)]:
                within = gaussian(values, values, calibration[kind])
                cross = gaussian(values, references[kind], calibration[kind]).mean(1)
                xx = reference_kernels[kind]
                row[f'type_{kind}_MMD2'] = float(xx + within.mean() - 2*cross.mean())
                if population == 'equal_typed_complete_n':
                    weights = rng.multinomial(common, np.full(common, 1/common), size=5000).astype(float)/common
                    draws[method, kind] = xx + np.einsum('bi,ij,bj->b', weights, within, weights, optimize=True) - 2*weights@cross
            summaries.append(row)
    points = {r['method']: r for r in summaries if r['population'] == 'equal_typed_complete_n'}
    contrasts = []
    for method in ('ELDA', 'ELDA_small'):
        for kind in ('counts', 'proportions'):
            delta = draws[method, kind] - draws['DiGress', kind]
            contrasts.append({'contrast': method+' minus DiGress', 'metric': 'type_'+kind+'_MMD2', 'n': common, 'point_difference': points[method]['type_'+kind+'_MMD2']-points['DiGress']['type_'+kind+'_MMD2'], 'exploratory95_low': float(np.quantile(delta, .025)), 'exploratory95_high': float(np.quantile(delta, .975))})
    write_csv(OUT / 'coverage.csv', coverage); write_csv(OUT / 'summary.csv', summaries); write_csv(OUT / 'contrasts.csv', contrasts)
    assert all(sha(p) == value for p, value in hashes.items())
    write(OUT / 'audit.json', {'passed': True, 'source_hashes_unchanged': True, 'all11390_reference_inventories_equal': True, 'all_six_metrics_retained': True, 'first256_attempts_per_method_retained': True, 'capacity_matched': False, 'common_typed_n': common, 'wall_seconds': time.monotonic()-started})
    print(json.dumps({'common_n': common, 'rows': summaries, 'contrasts': contrasts, 'wall_seconds': time.monotonic()-started}), flush=True)


if __name__ == '__main__':
    main()
