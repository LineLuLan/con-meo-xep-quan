"""Run one shard of a task list, one thread per task, one task per CPU.

Task line:  tag | file | counts | jobs | arguments
  file    000850 -> data/set_000850.json; 000850@hole150 cuts the sheet (see SHEETS)
  counts  "" keeps the quantities; "2,0,1" sets the quantity of each piece type (0 drops it)
  jobs    CPUs the task needs (1 for a block search)
  arguments of hpfn, with {in} and {out}; " && " chains a second command, which may use {out2};
  HPFN_X=1 in front of a command sets its environment
Results: out/results.jsonl (one line per task) and out/<tag>.json (layout).
"""
import base64, gzip, json, os, shlex, subprocess, sys, threading, time
from pathlib import Path

lines = [l for l in gzip.decompress(base64.b64decode(os.environ["TASKS"])).decode().splitlines() if l.strip()]
shard, shards = int(os.environ["SHARD"]), max(1, min(20, int(os.environ["SHARDS"])))
mine = lines[shard::shards]
cpus = int(os.environ.get("CPUS", os.cpu_count()))
out = Path("out"); out.mkdir(exist_ok=True)
free, cond, lock = cpus, threading.Condition(), threading.Lock()


def hole(x, y, r):
    return {"center": [x, y], "radius": r}


# Sheets that are not a full 6000 x 1500 rectangle.
SHEETS = {
    "hole50": {"holes": [hole(3000, 750, 50)]}, "hole150": {"holes": [hole(3000, 750, 150)]},
    "holes3": {"holes": [hole(1200, 400, 80), hole(3100, 1000, 80), hole(4900, 600, 80)]},
    "L": {"outline": [[0, 0], [6000, 0], [6000, 900], [4000, 900], [4000, 1500], [0, 1500]]},
    "slantend": {"outline": [[0, 0], [6000, 0], [5200, 1500], [0, 1500]]},
    "slantside": {"outline": [[0, 0], [6000, 0], [6000, 1200], [0, 1500]]},
}


def run(tag, file, counts, jobs, args):
    global free
    file, _, sheet = file.partition("@")
    src = Path("data") / f"set_{file}.json"
    if not src.exists():  # not one of the samples: take it from the public contest data
        import urllib.request
        tmp = out.parent / f"{tag}.tmp"
        for wait in (5, 15, 45, 90, 180, 300, 0):  # the server refuses many starts at once (503)
            try:
                tmp.write_bytes(urllib.request.urlopen(f"https://raw.githubusercontent.com/miqua2308/ITHackathon/main/train/set_{file}.json", timeout=60).read()); break
            except OSError:
                if not wait:
                    raise
                time.sleep(wait)
        json.loads(tmp.read_text()); src.parent.mkdir(exist_ok=True); tmp.replace(src)
    if counts:
        d = json.loads(src.read_text()); c = [int(x) for x in counts.split(",")]
        assert len(c) == len(d["pieces"]), tag
        d["pieces"] = [dict(p, quantity=k) for p, k in zip(d["pieces"], c) if k]
        src = out / f"{tag}.in.json"; src.write_text(json.dumps(d))
    if sheet:
        d = dict(json.loads(src.read_text()), sheet=SHEETS[sheet])
        src = out / f"{tag}.in.json"; src.write_text(json.dumps(d))
    t = time.time()
    try:
        so = se = ""
        for part in args.split(" && "):
            cmd = ["./hpfn"] + [a.replace("{in}", str(src)).replace("{out2}", str(out / f"{tag}.2.json")).replace("{out}", str(out / f"{tag}.json")) for a in shlex.split(part) if not a.startswith("HPFN_")]
            env = dict(a.split("=", 1) for a in shlex.split(part) if a.startswith("HPFN_"))
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=6000, env={**os.environ, "HPFN_DEBUG": "1", "RAYON_NUM_THREADS": str(jobs), **env})
            so += r.stdout; se += "".join(x for x in r.stderr.splitlines(True) if not x.startswith("trace "))
            if r.returncode:
                break
        row = dict(rc=r.returncode, stdout=so[-3000:], stderr=se[-12000:])
    except Exception as e:
        row = dict(rc=-1, stdout="", stderr=repr(e))
    row = dict(tag=tag, secs=round(time.time() - t, 1), **row)
    with lock, open(out / "results.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    with cond:
        free += jobs; cond.notify_all()



def guarded(tag, file, counts, jobs, args):
    global free
    try:
        run(tag, file, counts, jobs, args)
    except Exception as e:  # record it and give the CPUs back, or the next task waits forever
        with lock, open(out / "results.jsonl", "a") as f:
            f.write(json.dumps(dict(tag=tag, secs=0, rc=-1, stdout="", stderr=repr(e))) + "\n")
        with cond:
            free += jobs; cond.notify_all()


ts = []
for l in mine:
    tag, file, counts, jobs, args = [x.strip() for x in l.split("|", 4)]
    jobs = min(int(jobs), cpus)
    with cond:
        cond.wait_for(lambda: free >= jobs); free -= jobs
    th = threading.Thread(target=guarded, args=(tag, file, counts, jobs, args)); th.start(); ts.append(th)
for th in ts:
    th.join()
model = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?") if os.path.exists("/proc/cpuinfo") else "?"
print(f"shard {shard}: {len(mine)} tasks, {cpus} CPUs, {model}")
bad = sum(json.loads(l)["rc"] == -1 for l in open(out / "results.jsonl"))
if bad:
    print(f"{bad} tasks did not start"); sys.exit(1)
