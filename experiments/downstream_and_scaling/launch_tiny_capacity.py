"""Durable launcher for one fixed tiny-capacity pipeline."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE/'run_20261028_tiny_capacity_gpu'
PYTHON = '/path/to/conda/envs/autograph/bin/python'


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def environment():
    uuid = read(ROOT/'frozen_protocol.json')['hardware']['GPU_uuid']
    return {'PATH':str(Path(PYTHON).parent)+':/usr/bin:/bin', 'LANG':'C.UTF-8',
            'CUDA_VISIBLE_DEVICES':'GPU-'+uuid.removeprefix('GPU-'),
            'OPENBLAS_NUM_THREADS':'1', 'OMP_NUM_THREADS':'4',
            'MPLCONFIGDIR':'/tmp/elda_rebuttal_mpl'}


def watch():
    with (ROOT/'pipeline.log').open('a') as log:
        child = subprocess.Popen([PYTHON,'-u',str(HERE/'elda_tiny_capacity.py'),'pipeline'],
                                 cwd=str(HERE.parents[2]),env=environment(),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        while child.poll() is None:
            progress = {}
            for name, path in [('pipeline',ROOT/'STATUS.json'),('tiny',ROOT/'tiny/STATUS.json')]:
                if path.exists():
                    try: progress[name] = read(path)
                    except json.JSONDecodeError: pass
            write(ROOT/'JOB_STATUS.json',{'stage':'running','updated_utc':now(),'supervisor_pid':os.getpid(),'pipeline_pid':child.pid,'progress':progress})
            time.sleep(30)
    result = {'stage':'failed' if child.returncode else 'complete','updated_utc':now(),'exit_code':child.returncode,
              'log':str(ROOT/'pipeline.log'),'no_automatic_config_or_attempt_replacement':True}
    if child.returncode == 0:
        result['audit'] = read(ROOT/'evaluation/audit.json')
        assert result['audit']['passed']
    write(ROOT/'JOB_STATUS.json',result)


def launch():
    assert not (ROOT/'JOB.json').exists(), 'One launch only; inspect saved state before recovery'
    with (ROOT/'supervisor.log').open('a') as log:
        child = subprocess.Popen([PYTHON,'-u',str(Path(__file__)),'watch'],cwd=str(HERE.parents[2]),env=environment(),
                                 start_new_session=True,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    entry = {'created_utc':now(),'supervisor_pid':child.pid,'GPU_uuid':read(ROOT/'frozen_protocol.json')['hardware']['GPU_uuid'],
             'entrypoint':str(HERE/'elda_tiny_capacity.py'),'parameters':413238,'planned_updates':6000,'planned_attempts':256}
    write(ROOT/'JOB.json',entry)
    print(json.dumps(entry),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action',choices=('launch','watch'))
    globals()[parser.parse_args().action]()
