"""Run many trainings side by side, one core each, sharing the tracks in memory.

  COMMANDS=list bash train_v2/train_bank.sh ...       # writes a run down instead of starting it, once per run
  OMP_NUM_THREADS=1 python train_v2/train_many.py list

The tracks are loaded once, then every run is forked off and shares them: a run alone needs about 5 GB for them.
Each run is train.py --one-process with its own log file, and gives the same result as it would alone. Linux only in
practice (macOS does not support forking well).
"""
import gc
import os
import runpy
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'env_v2'))
sys.path.insert(0, os.path.join(HERE, '..', 'track_bank'))

import bank as B                                                          # noqa: E402
import race_env_v2 as R                                                   # noqa: E402

runs = [r.split('\0') for r in open(sys.argv[1]).read().split('\0\0') if r]
t = time.time()
need = {}
for _, *args in runs:
    need.update(dict.fromkeys(B.train_entries(dead=float(args[args.index('--dead-ends') + 1]))))
R.preload(need)
print(f'{len(need)} tracks loaded in {time.time() - t:.0f} s, starting {len(runs)} runs', flush=True)
gc.collect()
gc.freeze()                                                               # keeps the shared memory shared
pids = {}
for log, *args in runs:
    pid = os.fork()
    if pid == 0:
        f = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.dup2(f, 1)
        os.dup2(f, 2)
        sys.argv = ['train.py', *args, '--one-process']
        code = 1
        try:
            runpy.run_path(os.path.join(HERE, 'train.py'), run_name='__main__')
            code = 0
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else int(e.code is not None)
        except BaseException:
            import traceback
            traceback.print_exc()
        sys.stdout.flush()
        os._exit(code)
    pids[pid] = log
failed = []
while pids:
    pid, status = os.wait()
    log = pids.pop(pid)
    ok = status == 0
    failed += [] if ok else [log]
    print(f'[{time.strftime("%H:%M:%S")}] {"done" if ok else "FAILED"}: {log}', flush=True)
sys.exit(bool(failed))
