"""Sample per-thread CPU time of a process tree once a second.

Writes rows: epoch, pid, tid, thread name, cpu fraction of one core over the last interval.
Used to see whether one host thread is pinned at 100% while the GPUs wait.
"""
import os
import sys
import time

root, out_path = int(sys.argv[1]), sys.argv[2]
HZ = os.sysconf("SC_CLK_TCK")


def descendants(root_pid):
    kids = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open(f"/proc/{p}/stat") as f:
                s = f.read()
            ppid = int(s[s.rindex(")") + 2:].split()[1])
            kids.setdefault(ppid, []).append(int(p))
        except (OSError, ValueError):
            pass
    todo, seen = [root_pid], []
    while todo:
        x = todo.pop()
        seen.append(x)
        todo.extend(kids.get(x, []))
    return seen


def snapshot():
    snap = {}
    for pid in descendants(root):
        try:
            for tid in os.listdir(f"/proc/{pid}/task"):
                with open(f"/proc/{pid}/task/{tid}/stat") as f:
                    s = f.read()
                name = s[s.index("(") + 1:s.rindex(")")]
                fields = s[s.rindex(")") + 2:].split()
                snap[(pid, int(tid))] = (name, int(fields[11]) + int(fields[12]))
        except OSError:
            pass
    return snap


prev, tprev = snapshot(), time.time()
with open(out_path, "w") as out:
    while os.path.exists(f"/proc/{root}"):
        time.sleep(1.0)
        cur, tcur = snapshot(), time.time()
        for key, (name, ticks) in cur.items():
            if key in prev:
                frac = (ticks - prev[key][1]) / HZ / (tcur - tprev)
                if frac >= 0.02:
                    out.write(f"{tcur:.2f},{key[0]},{key[1]},{name},{frac:.3f}\n")
        out.flush()
        prev, tprev = cur, tcur
