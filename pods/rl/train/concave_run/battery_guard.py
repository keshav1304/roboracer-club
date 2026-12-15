"""Run9: keeps the Mac from dying during overnight training on a weak charger.

Every minute it logs battery %, the Mac's total power draw, what the charger supplies and the battery drain to
<log dir>/power.log, and acts on the battery level:
- at or below --eco % while draining: eco mode. Training is paused for part of every 20 s (SIGSTOP / SIGCONT on
  train.py and its workers), running only the share the charger can cover. That share starts at --duty and is adjusted
  every 10 minutes: down 0.1 if the battery fell, up 0.1 if it rose. Training is the same, just slower.
  (Efficiency-cores-only mode was tried and was 14x slower, so it isn't used.)
- at or above --full %: back to full speed.
- at or below --stop % while draining: creates the stop file. train.py then saves interrupted.zip and exits, and the
  overnight script starts nothing else.
On exit (including Ctrl-C or kill) every paused process is resumed.

Usage: python3 battery_guard.py <log dir> <stop file> [--eco 30] [--full 50] [--stop 12] [--duty 0.5]
       python3 battery_guard.py --status        # one reading, no actions
"""
import argparse, os, re, signal, subprocess, sys, time

CYCLE = 20.0                                  # seconds per run/pause cycle in eco mode


def battery():
    d = subprocess.run(['ioreg', '-rn', 'AppleSmartBattery'], capture_output=True, text=True).stdout
    top = lambda k: int(re.search(r'^\s*"%s" = (\d+)' % k, d, re.M).group(1))      # noqa: E731
    tel = lambda k: int(re.search(r'"%s"=(\d+)' % k, d).group(1))                   # noqa: E731
    signed = lambda x: x - 2 ** 64 if x > 2 ** 63 else x                              # noqa: E731
    amp = signed(top('InstantAmperage'))
    load = signed(tel('SystemLoad')) / 1000
    return {'pct': top('CurrentCapacity'), 'load_w': load if 0 < load < 500 else None,
            'adapter_w': tel('SystemPowerIn') / 1000, 'drain_w': -amp * top('Voltage') / 1e6,
            'plugged': '"ExternalConnected" = Yes' in d,
            'acc': (tel('AccumulatedSystemLoad'), tel('SystemLoadAccumulatorCount'),
                    tel('AccumulatedSystemPowerIn'), tel('SystemPowerInAccumulatorCount'))}


def averages(old, new):
    """Mac draw and charger supply in W, averaged between two readings (the Mac updates its totals once a minute)."""
    if old is None or new[1] <= old[1] or new[3] <= old[3]:
        return None
    return (new[0] - old[0]) / (new[1] - old[1]) / 1000, (new[2] - old[2]) / (new[3] - old[3]) / 1000


def training_pids():
    """train.py processes and all their descendants (the SubprocVecEnv workers)."""
    ps = subprocess.run(['ps', '-A', '-o', 'pid=,ppid=,command='], capture_output=True, text=True).stdout
    rows = [ln.split(None, 2) for ln in ps.splitlines() if ln.strip()]
    kids = {}
    for r in rows:
        if len(r) >= 2:
            kids.setdefault(int(r[1]), []).append(int(r[0]))
    # only real Python processes: a shell whose command line merely mentions train.py must not match
    out = [int(r[0]) for r in rows if len(r) == 3 and 'train_v2/train.py' in r[2]
           and os.path.basename(r[2].split()[0]).lower().startswith('python')]
    todo = list(out)
    while todo:
        for k in kids.get(todo.pop(), []):
            out.append(k)
            todo.append(k)
    return sorted(set(out))


def signal_all(sig):
    for p in training_pids():
        try:
            os.kill(p, sig)
        except OSError:
            pass


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('logdir', nargs='?')
    ap.add_argument('stopfile', nargs='?')
    ap.add_argument('--eco', type=int, default=30)
    ap.add_argument('--full', type=int, default=50)
    ap.add_argument('--stop', type=int, default=12)
    ap.add_argument('--duty', type=float, default=0.5)
    ap.add_argument('--status', action='store_true')
    a = ap.parse_args()
    if a.status:
        print(battery())
        raise SystemExit

    def resume_and_exit(*_):
        signal_all(signal.SIGCONT)
        sys.exit(0)
    signal.signal(signal.SIGTERM, resume_and_exit)
    signal.signal(signal.SIGINT, resume_and_exit)
    signal.signal(signal.SIGHUP, resume_and_exit)

    path = os.path.join(a.logdir, 'power.log')
    eco, duty, mark = False, a.duty, None              # mark = (time, battery %) at the last duty adjustment
    last_log, last_acc = 0.0, None
    try:
        while True:
            b = battery()
            draining = b['drain_w'] > 1.0
            note = ''
            if not eco and b['pct'] <= a.eco and draining:
                eco, mark = True, (time.time(), b['pct'])
                note = f'ECO ON (running {duty:.0%} of the time)'
            elif eco and b['pct'] >= a.full:
                eco = False
                signal_all(signal.SIGCONT)
                note = 'ECO OFF (full speed)'
            if eco and time.time() - mark[0] >= 600:
                old = duty
                if b['pct'] < mark[1]:
                    duty = max(0.2, duty - 0.1)
                elif b['pct'] > mark[1]:
                    duty = min(1.0, duty + 0.1)
                if duty != old:
                    note += f' duty {old:.0%} -> {duty:.0%} (battery {mark[1]}% -> {b["pct"]}% in 10 min)'
                mark = (time.time(), b['pct'])
            if b['pct'] <= a.stop and draining and not os.path.exists(a.stopfile):
                open(a.stopfile, 'w').write(time.strftime('%H:%M:%S') + f" battery {b['pct']}%\n")
                eco = False
                signal_all(signal.SIGCONT)                   # let train.py run so it can save and exit
                note += ' STOP FILE CREATED'
            if note or time.time() - last_log >= 60:
                last_log = time.time()
                avg = averages(last_acc, b['acc'])
                last_acc = b['acc']
                avg_txt = f"avg: mac {avg[0]:5.1f} W, charger {avg[1]:5.1f} W" if avg else 'avg: -'
                with open(path, 'a') as f:
                    f.write(f"{time.strftime('%H:%M:%S')} battery {b['pct']:3d}%  {avg_txt}  "
                            f"(now: mac {b['load_w'] or 0:4.1f} W, battery drain {b['drain_w']:5.1f} W)  "
                            f"{f'eco {duty:.0%}' if eco else 'full'}  {note}\n")
            if eco and duty < 1.0:                           # one run/pause cycle
                signal_all(signal.SIGCONT)
                time.sleep(CYCLE * duty)
                signal_all(signal.SIGSTOP)
                time.sleep(CYCLE * (1 - duty))
                signal_all(signal.SIGCONT)
            else:
                time.sleep(CYCLE)
    finally:
        signal_all(signal.SIGCONT)
