"""Run the final cohort analysis after or concurrently with the rollout."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time


def analyse(record):
    from analysis import per_record
    per_record(record)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--wait',action='store_true',help='Process each record as soon as the rollout is ready.')
    args=ap.parse_args()
    os.environ['OPENBLAS_NUM_THREADS']='1'
    here=Path(__file__).resolve().parent
    package=here.parent
    if args.wait:
        while len(list((package/'records').glob('*/model.pt')))<21:
            time.sleep(5)
    records=sorted(p.parent.name for p in (package/'records').glob('*/model.pt'))
    assert len(records)==21
    waiting=set(records);pending={}
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:
        while waiting or pending:
            for record,job in list(pending.items()):
                if job.done():
                    job.result()
                    del pending[record]
            for record in list(waiting):
                if (package/'rollout/records'/record/'READY.json').is_file():
                    pending[record]=workers.submit(analyse,record)
                    waiting.remove(record)
                elif not args.wait:
                    raise FileNotFoundError(f'Unfinished rollout for {record}')
            if waiting or pending: time.sleep(3)
    from analysis import aggregate
    from figures import stages,mechanism,case
    aggregate(); stages(); mechanism(); case()
    for record in records:
        ready=package/'rollout/sensitivity'/record/'READY.json'
        while args.wait and not ready.is_file(): time.sleep(5)
        if not ready.is_file(): raise FileNotFoundError(ready)
    from step_sensitivity import evaluate
    evaluate()
    from tables import summarise
    summarise()
    print('Complete: 21 records, mechanism tables, case figure and step-size checks.',flush=True)


if __name__=='__main__':
    main()
