"""Post-run failure replay and independently rebuilt summary of frozen attempts."""
import json
import statistics
from collections import Counter
from pathlib import Path

import torch

from audit_frozen import HERE, read, sha, write
from gru_endpoint_pilot import runtime

ROOT = HERE/'run_20261028_tiny_capacity_gpu'


def main():
    torch.set_num_threads(2)
    assert read(ROOT/'evaluation/audit.json')['passed']
    tok, Grammar = runtime()
    rows = read(ROOT/'tiny/all_attempts.json')
    details = []; mismatches = []
    for row in rows:
        i = row['attempt']; directory = ROOT/f'tiny/attempts/attempt_{i:04d}'
        sequence = torch.load(directory/'tokens.pt', map_location='cpu', weights_only=True).tolist()
        grammar = Grammar(tok, 1, 'cpu', mask_mode='reference'); state = grammar.states[0]
        first = None
        for position in range(1, len(sequence)):
            # The generation grammar starts processed=1: SOS is excluded.
            if position > 1:
                grammar._advance(state, sequence[position-1])
            allowed = grammar._allowed(state)
            if sequence[position] not in allowed:
                first = {'position':position,'token':sequence[position],'expect':state.get('expect'),
                         'legal_choices':len(allowed),'EOS':sequence[position]==tok.eos,
                         'terminal':position==len(sequence)-1}
                break
        if first is not None:
            expected = not row['token_decode_valid'] and first['EOS'] and first['terminal'] and first['legal_choices']==0
            if not expected: mismatches.append({'attempt':i,**first})
        elif not row['token_decode_valid']:
            mismatches.append({'attempt':i,'reason':'Parser failure without an empty-mask EOS in replay'})
        details.append({'attempt':i,'native_complete':row['native_complete'],'strict_Yosys':row['strict_pass'] and row['yosys_valid'],
                        'first_outside_grammar':first})
    write(ROOT/'evaluation/dead_end_replay.json',{'attempts':details,'unexpected_mismatches':mismatches})
    assert not mismatches, mismatches[:3]
    stages = Counter(r['failure_stage'] for r in rows)
    complete = [r for r in rows if r['native_complete']]
    trace = read(ROOT/'tiny/training_trace.json'); training = read(ROOT/'tiny/training_complete.json')
    native = sum(r['native_complete'] for r in rows); passes = sum(r['strict_pass'] and r['yosys_valid'] for r in rows)
    assert native==106 and passes==99 and len(rows)==256
    report = {'passed':True,'postrun_script_sha256':sha(Path(__file__)),
              'all256_attempts_replayed':True,'original_artifacts_unchanged':True,
              'native_complete':native,'strict_Yosys':passes,'failure_stages':dict(stages),
              'empty_mask_forced_EOS_failures':sum(r['first_outside_grammar'] is not None for r in details),
              'dead_end_expect_counts':dict(Counter(r['first_outside_grammar']['expect'] for r in details if r['first_outside_grammar'])),
              'not_a_successful_EOS_completion_rate':True,
              'complete_cell_count_min':min(r['cell_count'] for r in complete),
              'complete_cell_count_median':statistics.median(r['cell_count'] for r in complete),
              'complete_cell_count_max':max(r['cell_count'] for r in complete),
              'training_seconds':training['seconds'],'training_updates':training['terminal_step'],
              'training_targets':training['terminal_targets_seen'],
              'initial_validation_NLL':trace[0]['validation_NLL'],'selected_validation_NLL':training['selected_validation_NLL'],
              'scope':'Negative fixed-configuration result. Parameter count matched, but hidden6 vocabulary bottleneck, optimization and cross-method exposure remain confounded. EOS alone does not certify completion; all150invalid traces end via empty-mask safety fallback. No resampling or effect-based checkpoint change.'}
    write(ROOT/'POSTRUN_REVIEW.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
