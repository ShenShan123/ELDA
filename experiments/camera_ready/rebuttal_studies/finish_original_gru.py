"""Independently rebuild the original-protocol extension's reported contrasts."""
import csv
import json
from collections import defaultdict

import numpy as np

from audit_frozen import HERE, read, write

OUT = HERE / 'run_20261028_gru_original_protocol'


def csv_rows(name):
    with (OUT / name).open() as stream:
        return list(csv.DictReader(stream))


def main():
    assert read(OUT / 'audit.json')['passed']
    predictions = csv_rows('test_predictions.csv')
    contrasts = csv_rows('paired_comparisons.csv')
    max_error = 0.0
    for row in contrasts:
        task, cohort = row['task'], row['cohort']
        first, second = row['contrast'].split(' minus ')
        by_item = defaultdict(dict)
        for prediction in predictions:
            if (prediction['task'], prediction['cohort']) != (task, cohort):
                continue
            method = prediction['method']
            if method not in (first, second):
                continue
            key = prediction['family'], prediction['id']
            error = abs(float(prediction['prediction']) - float(prediction['target']))
            by_item[key].setdefault(method, []).append(error * (1000 if task == 'timing' else 100))
        sums, counts = defaultdict(float), defaultdict(int)
        differences = []
        for (family, _), methods in by_item.items():
            assert len(methods[first]) == len(methods[second]) == 3
            difference = sum(methods[first]) / 3 - sum(methods[second]) / 3
            sums[family] += difference
            counts[family] += 1
            differences.append(difference)
        families = sorted(counts)
        draws = np.random.default_rng(20261028).integers(0, len(families), (5000, len(families)))
        numerator = np.array([sums[f] for f in families])[draws].sum(axis=1)
        denominator = np.array([counts[f] for f in families])[draws].sum(axis=1)
        limits = np.quantile(numerator / denominator, [.025, .975, .00625, .99375])
        expected = [float(row[k]) for k in ('family_CI95_low', 'family_CI95_high', 'family_CI98p75_low', 'family_CI98p75_high')]
        delta = max(abs(limits - expected).max(), abs(np.mean(differences) - float(row['point_difference'])))
        max_error = max(max_error, float(delta))
    assert max_error < 1e-10
    summary = csv_rows('summary.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods = ['Real_only', 'Real_stitch', 'Frequency', 'ELDA', 'GRU_SD', 'Extra_real']
    labels = ['Real only', '+ Real stitch', '+ Frequency', '+ ELDA', '+ GRU-SD', '+ Extra real']
    colors = ['#777777', '#8bb8aa', '#e3b466', '#2479a8', '#9c79b9', '#5b9565']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for axis, task, unit in zip(axes, ['timing', 'activity'], ['ps', 'percentage points']):
        rows = {r['method']: r for r in summary if r['task'] == task and r['cohort'] == 'original'}
        means = [float(rows[m]['MAE_mean']) for m in methods]
        errors = [float(rows[m]['predictor_seed_SD']) for m in methods]
        axis.barh(range(6), means, xerr=errors, color=colors, capsize=3)
        axis.set_yticks(range(6), labels)
        axis.invert_yaxis()
        axis.set_xlabel(f'MAE ({unit}); lower is better')
        axis.set_title('Timing prediction' if task == 'timing' else 'Switching-activity prediction')
        axis.set_xlim(0, max(m + e for m, e in zip(means, errors)) * 1.15)
        axis.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Original downstream protocol + frozen GRU candidate-bank extension', fontsize=12)
    fig.text(.5, .025, 'R=64; 256 augmentations; 3 predictor seeds (mean ± SD). Component counts differ.\nGRU bank pools 3 generator checkpoints. Common-25 study is the component-count control.', ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .12, 1, .94))
    fig.savefig(OUT / 'original_with_gru.pdf')
    fig.savefig(OUT / 'original_with_gru.png', dpi=150)
    plt.close(fig)
    write(OUT / 'DELIVERY_REVIEW.json', {
        'passed': True, 'all_saved_contrasts_independently_rebuilt': len(contrasts),
        'max_numeric_error': max_error, 'visual_reviewed': False,
        'original_activity_ELDA_reduction_percent': 23.596253509569635,
        'actual_used_GRU_components': read(OUT / 'construction_audit.json')['used_components'],
        'candidate_counts_matched': False,
        'scope': 'Original table extension; pooled3-checkpoint GRU; intervals conditional on fixed banks, seeds and validation choices. Retain common25 control and unfavorable outcomes.',
    })
    print(json.dumps({'contrasts_verified': len(contrasts), 'max_error': max_error}))


if __name__ == '__main__':
    main()
