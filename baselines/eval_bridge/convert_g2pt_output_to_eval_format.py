#!/usr/bin/env python3
"""Evaluation adapter scaffold. Converts baseline outputs to the shared eval schema only."""
from common_eval_schema import EvalRecord

def convert(*args, **kwargs):
    raise NotImplementedError('Phase 1 scaffold only; implement format conversion without changing generation logic.')

if __name__ == '__main__':
    print('evaluation adapter scaffold only')
