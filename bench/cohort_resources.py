"""Sample each rollout process tree and gzserver from the same guest /proc pass."""
from pathlib import Path
import os
import time

TICKS = os.sysconf("SC_CLK_TCK")
PAGE_KIB = os.sysconf("SC_PAGE_SIZE") // 1024


def descendants(pid, children):
    todo = [pid]
    while todo:
        target = todo.pop()
        yield target
        todo.extend(children.get(target, ()))


class ProcessSampler:
    def __init__(self, roots):
        self.roots = roots
        self.last_tree_ticks = [0] * len(roots)
        self.last_gz_ticks = [0] * len(roots)
        self.identities = {}
        self.gz_identities = {}

    def sample(self):
        begin = time.monotonic()
        rows, children = {}, {}
        for entry in os.scandir("/proc"):
            if not entry.name.isdecimal():
                continue
            pid = int(entry.name)
            try:
                raw = (Path(entry.path) / "stat").read_text()
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
            close = raw.rfind(")")
            name = raw[raw.find("(")+1:close]
            fields = raw[close+2:].split()
            ppid, start = int(fields[1]), int(fields[19])
            user_sys = int(fields[11])+int(fields[12])
            reaped = int(fields[13])+int(fields[14])
            rows[pid] = (name,start,user_sys,reaped,int(fields[21])*PAGE_KIB)
            children.setdefault(ppid, []).append(pid)
        workers = []
        for i, root in enumerate(self.roots):
            current = rows.get(root)
            # A later unrelated task can reuse a terminated worker's PID.
            if current:
                self.identities.setdefault(root, current[1])
            owned = list(descendants(root,children)) if current and self.identities[root]==current[1] else []
            seen = [rows[pid] for pid in owned if pid in rows]
            servers = [pid for pid in owned if pid in rows and rows[pid][0] == "gzserver"]
            tree_ticks = sum(own+reaped for _,_,own,reaped,_ in seen)
            self.last_tree_ticks[i] = max(self.last_tree_ticks[i], tree_ticks)
            if servers:
                for pid in servers:
                    row = rows[pid]
                    key = (i,pid,row[1])
                    self.gz_identities[key] = max(self.gz_identities.get(key,0), row[2])
                self.last_gz_ticks[i] = sum(v for key,v in self.gz_identities.items() if key[0]==i)
            workers.append(dict(worker=i,root_pid=root,pids=owned,gzserver_pids=servers,
                                rss_kib=sum(v[4] for v in seen),gzserver_rss_kib=sum(rows[p][4] for p in servers),
                                tree_cpu_s=self.last_tree_ticks[i]/TICKS,gzserver_cpu_s=self.last_gz_ticks[i]/TICKS))
        return dict(begin=begin,end=time.monotonic(),workers=workers,
                    tree_rss_kib=sum(v["rss_kib"] for v in workers),
                    gzserver_rss_kib=sum(v["gzserver_rss_kib"] for v in workers),
                    tree_cpu_s=sum(v["tree_cpu_s"] for v in workers),
                    gzserver_cpu_s=sum(v["gzserver_cpu_s"] for v in workers))


def summarize(samples, release, end):
    selected = [s["processes"] for s in samples if release and end and release <= s["processes"]["begin"] <= end]
    if not selected:
        return {}
    def peak(rows):
        p = max(rows,key=lambda s:s["tree_rss_kib"])
        return {"tree_rss_kib":p["tree_rss_kib"],"gzserver_rss_at_tree_peak_kib":p["gzserver_rss_kib"],
                "tree_peak_monotonic":p["begin"],"gzserver_peak_rss_kib":max(s["gzserver_rss_kib"] for s in rows),
                "worker_rss_at_tree_peak_kib":[w["rss_kib"] for w in p["workers"]]}
    elapsed=selected[-1]["begin"]-selected[0]["begin"]
    cpu=selected[-1]["tree_cpu_s"]-selected[0]["tree_cpu_s"]
    gz=selected[-1]["gzserver_cpu_s"]-selected[0]["gzserver_cpu_s"]
    return {"timed":peak(selected),"lifetime":peak([s["processes"] for s in samples]),
            "timed_observed_s":elapsed,"timed_tree_cpu_s":cpu,"timed_gzserver_cpu_s":gz,
            "timed_tree_mean_cores":cpu/elapsed if elapsed else None,"timed_gzserver_mean_cores":gz/elapsed if elapsed else None,
            "timed_samples":len(selected),"sample_scan_max_s":max(s["end"]-s["begin"] for s in selected),
            "all_servers_observed_together":max(sum(len(w["gzserver_pids"]) for w in s["workers"]) for s in selected)}
