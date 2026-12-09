"""Durable, single-GPU supervision of the fixed validation search."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE/'run_20261028_tiny_factorized_search'
PYTHON = '/path/to/conda/envs/autograph/bin/python'


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path,data):
    path=Path(path); temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n'); temporary.replace(path)


def environment():
    uuid=read(ROOT/'frozen_protocol.json')['hardware']['GPU_uuid']
    return {'PATH':str(Path(PYTHON).parent)+':/usr/bin:/bin','LANG':'C.UTF-8',
            'CUDA_VISIBLE_DEVICES':'GPU-'+uuid.removeprefix('GPU-'),
            'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4','MPLCONFIGDIR':'/tmp/elda_rebuttal_mpl'}


def watch():
    with (ROOT/'pipeline.log').open('a') as log:
        child=subprocess.Popen([PYTHON,'-u',str(HERE/'elda_tiny_followup.py'),'pipeline'],
                               cwd=str(HERE.parents[2]),env=environment(),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        while child.poll() is None:
            progress={}
            for path in [ROOT/'STATUS.json',*sorted((ROOT/'trials').glob('*/STATUS.json'))]:
                if path.exists():
                    try:progress[str(path.relative_to(ROOT))]=read(path)
                    except json.JSONDecodeError:pass
            write(ROOT/'JOB_STATUS.json',{'stage':'running','updated_utc':now(),'supervisor_pid':os.getpid(),'pipeline_pid':child.pid,'progress':progress})
            time.sleep(30)
    value={'stage':'failed' if child.returncode else 'complete','updated_utc':now(),'exit_code':child.returncode,
           'log':str(ROOT/'pipeline.log'),'no_automatic_search_expansion_or_attempt_replacement':True}
    if child.returncode==0:
        value['audit']=read(ROOT/'evaluation/audit.json'); assert value['audit']['passed']
    write(ROOT/'JOB_STATUS.json',value)


def launch():
    assert not (ROOT/'JOB.json').exists(),'Job already launched; inspect state before recovery'
    with (ROOT/'supervisor.log').open('a') as log:
        child=subprocess.Popen([PYTHON,'-u',str(Path(__file__)),'watch'],cwd=str(HERE.parents[2]),env=environment(),
                               start_new_session=True,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    data={'created_utc':now(),'supervisor_pid':child.pid,'pilot_trials':3,'pilot_updates_each':500,
          'selected_total_updates':6000,'all_trial_total_updates_max':7000,'new_generation_attempts':256,
          'entrypoint':str(HERE/'elda_tiny_followup.py')}
    write(ROOT/'JOB.json',data); print(json.dumps(data),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('launch','watch'));globals()[p.parse_args().action]()
