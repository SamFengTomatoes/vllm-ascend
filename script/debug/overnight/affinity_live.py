"""Linux 宿主机，只操作已确认的五个 vLLM 进程，不停服、不改 cpuset。
snapshot --container NAME --pids CORE TP0 TP1 TP2 TP3 --cpus LIST0 LIST1 LIST2 LIST3 LIST4 --state NEW.json
apply --state FILE  /  verify --state FILE --expect bound
restore --state FILE  /  verify --state FILE --expect original
每次覆盖一个进程所有活线程。绑定后出生的线程没有原始快照，还原时采用该进程主线程的原始集合。
"""

import argparse
import fcntl
import json
import os
import signal
import stat
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

PROC = Path("/proc")
ROLES = ("core", "tp0", "tp1", "tp2", "tp3")
PASSES = 5


def check(condition, message):
    if not condition:
        raise ValueError(message)


def cpus(spec):
    check(isinstance(spec, str) and spec.isascii(), "bad cpulist")
    result = set()
    for part in spec.split(","):
        ends = part.split("-")
        check(len(ends) <= 2 and all(n.isdigit() for n in ends), "bad cpulist")
        a, b = int(ends[0]), int(ends[-1])
        check(0 <= a <= b < 262144, "cpu range")
        group = set(range(a, b + 1))
        check(not (group & result), "duplicate cpu")
        result.update(group)
    return result


def compact(mask):
    out = []
    a = b = None
    for cpu in sorted(mask):
        if b is None or cpu != b + 1:
            if b is not None:
                out.append(str(a) if a == b else f"{a}-{b}")
            a = cpu
        b = cpu
    check(b is not None, "empty affinity")
    out.append(str(a) if a == b else f"{a}-{b}")
    return ",".join(out)


def start(folder, number):
    text = (folder / "stat").read_text()
    check(text.split(" ", 1)[0] == str(number), "stat identity mismatch")
    fields = text.rsplit(")", 1)[1].split()
    check(fields[0] not in ("Z", "X", "x"), "dead process or thread")
    return int(fields[19])


def group(folder):
    return sorted((folder / "cgroup").read_text().splitlines())


def container_info(name):
    check(
        name and name.isascii() and name[0] not in "-." and all(c.isalnum() or c in "_.-" for c in name),
        "invalid container",
    )
    line = subprocess.check_output(
        [
            "docker",
            "inspect",
            "--type",
            "container",
            "--format",
            "{{.Id}} {{.State.Running}} {{.State.Pid}}",
            name,
        ],
        text=True,
        timeout=15,
    )
    cid, running, raw = line.split()
    init = int(raw)
    check(
        len(cid) == 64 and all(c in "0123456789abcdef" for c in cid) and running == "true" and init > 1,
        "container not running",
    )
    folder = PROC / str(init)
    groups = group(folder)
    check(
        any(item.removesuffix(".scope").split("-")[-1] == cid for row in groups for item in row.split("/")[1:]),
        "container cgroup lacks full ID",
    )
    return {
        "id": cid,
        "init": init,
        "start": start(folder, init),
        "group": groups,
        "boot": (PROC / "sys/kernel/random/boot_id").read_text().strip(),
    }


def process(host, role, pid):
    check(type(pid) is int and pid > 1 and pid != host["init"], "invalid target pid")
    folder = PROC / str(pid)
    birth = start(folder, pid)
    title = (folder / "cmdline").read_bytes().split(b"\0", 1)[0].decode().strip()
    if role == "core":
        valid = title in {"VLLM::EngineCore", "VLLM::EngineCore_DP0"}
    else:
        base, sep, ep = title.partition("_EP")
        valid = base == "VLLM::Worker_TP" + role[-1] and (not sep or (ep.isascii() and ep.isdigit()))
    check(valid, "wrong process title for " + role)
    check(group(folder) == host["group"], "wrong cgroup for " + role)
    check(start(folder, pid) == birth, "pid reused")
    return {"pid": pid, "title": title, "start": birth}


def leader(host, role, entry):
    now = process(host, role, entry["pid"])
    check(
        all(entry[k] == value for k, value in now.items()),
        role + " PID/starttime changed",
    )


def task(host, pid, tid):
    folder = PROC / str(pid) / "task" / str(tid)
    birth = start(folder, tid)
    check(group(folder) == host["group"], "thread cgroup mismatch")
    owners = [line.split()[1:] for line in (folder / "status").read_text().splitlines() if line.startswith("Tgid:")]
    check(owners == [[str(pid)]], "thread owner mismatch")
    return birth


def scan(host, role, entry):
    leader(host, role, entry)
    pid = entry["pid"]
    found = {}
    for item in (PROC / str(pid) / "task").iterdir():
        tid = int(item.name)
        try:
            birth = task(host, pid, tid)
            allowed = compact(os.sched_getaffinity(tid))
            check(start(item, tid) == birth, "TID reused while reading")
        except (FileNotFoundError, ProcessLookupError):
            continue
        found[str(tid)] = {"start": birth, "mask": allowed}
    check(
        str(pid) in found and found[str(pid)]["start"] == entry["start"],
        role + " missing leader",
    )
    leader(host, role, entry)
    return found


def save(path, data, create=False):
    buf = (json.dumps(data, sort_keys=True) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(buf)
            f.flush()
            os.fsync(f.fileno())
            if create:
                os.link(tmp, path)
            else:
                os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def disjoint(masks):
    used = set()
    for spec in masks:
        group = cpus(spec)
        check(used.isdisjoint(group), "overlapping CPU lists")
        used.update(group)


def snapshot(name, pids, masks):
    disjoint(masks)
    check(
        len(set(pids)) == len(pids) == len(masks) == 5,
        "five distinct PIDs and masks required",
    )
    host = container_info(name)
    allowed = os.sched_getaffinity(host["init"])
    data = {"format": 1, "host": host, "roles": {}, "mode": "original"}
    for i, role in enumerate(ROLES):
        entry = process(host, role, pids[i])
        mask = cpus(masks[i])
        check(mask <= allowed, role + " outside container init allowed CPUs")
        entry["target"] = compact(mask)
        entry["threads"] = scan(host, role, entry)
        data["roles"][role] = entry
    return data


def desired(entry, tid, now, mode):
    old = entry["threads"].get(tid)
    hot = old is None or old["start"] != now["start"]
    leader_mask = entry["threads"][str(entry["pid"])]["mask"]
    return (entry["target"] if mode == "bound" else leader_mask if hot else old["mask"]), hot


def describe(entry, live, mode):
    bad = []
    hot = 0
    for tid, record in live.items():
        expect, new = desired(entry, tid, record, mode)
        hot += int(new)
        if record["mask"] != expect:
            bad.append(int(tid))
    return {
        "pid": entry["pid"],
        "threads": len(live),
        "target": entry["target"],
        "affinities": dict(Counter(r["mask"] for r in live.values())),
        "hot": hot,
        "departed": len(entry["threads"]) - len(live) + hot,
        "mismatches": len(bad),
        "bad_tids": bad[:16],
    }


def rewrite(host, role, entry, mode):
    pid = entry["pid"]
    for _ in range(PASSES):
        live = scan(host, role, entry)
        for key, record in live.items():
            expected, _ = desired(entry, key, record, mode)
            if record["mask"] == expected:
                continue
            tid = int(key)
            cpuset = cpus(expected)
            try:
                leader(host, role, entry)
                check(
                    task(host, pid, tid) == record["start"],
                    "thread replaced before set",
                )
                os.sched_setaffinity(tid, cpuset)
                got = os.sched_getaffinity(tid)
                check(task(host, pid, tid) == record["start"], "thread replaced after set")
                check(got == cpuset, role + " kernel clipped requested CPUs")
            except (ProcessLookupError, FileNotFoundError):
                if tid == pid:
                    raise
            except (OSError, ValueError):
                if mode != "original":
                    raise
                # 继续还原同进程中可操作的兄弟线程，最后按实读掩码重试和报告。
        post = scan(host, role, entry)
        summary = describe(entry, post, mode)
        if not summary["mismatches"]:
            return summary
    return summary


def inspect_all(data, mode, write=False):
    host = data["host"]
    results = {}
    errors = {}
    for role in ROLES:
        entry = data["roles"][role]
        try:
            if write:
                results[role] = rewrite(host, role, entry, mode)
            else:
                results[role] = describe(entry, scan(host, role, entry), mode)
            if results[role]["mismatches"]:
                errors[role] = "affinity mismatch"
        except (OSError, ValueError) as exc:
            errors[role] = str(exc)
            if write and mode == "bound":
                break
    return {"ok": not errors, "expect": mode, "roles": results, "errors": errors}


def validate(data):
    check(data["format"] == 1 and set(data["roles"]) == set(ROLES), "unknown state")
    host = data["host"]
    check(container_info(host["id"]) == host, "container changed")
    entries = list(data["roles"].values())
    check(len({v["pid"] for v in entries}) == 5, "duplicate pid")
    for e in entries:
        check(e["threads"][str(e["pid"])]["start"] == e["start"], "bad leader snapshot")
        cpus(e["target"])
        for record in e["threads"].values():
            cpus(record["mask"])


def rollback(path, data):
    validate(data)
    result = inspect_all(data, "original", True)
    if result["ok"]:
        result = inspect_all(data, "original")
    data["mode"] = "original" if result["ok"] else "restore_incomplete"
    save(path, data)
    return result


def execute(args):
    path = args.state
    if args.action == "snapshot":
        data = snapshot(args.container, args.pids, args.cpus)
        result = inspect_all(data, "original")
        check(result["ok"], "snapshot drift")
        save(path, data, True)
        return result
    info = path.lstat()
    check(
        stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
        "state must be private, owned, regular",
    )
    data = json.loads(path.read_text())
    validate(data)
    if args.action == "verify":
        return inspect_all(data, args.expect)
    if args.action == "restore":
        if data["mode"] == "original":
            return inspect_all(data, "original")
        return rollback(path, data)
    check(
        args.action == "apply" and data["mode"] == "original",
        "restore before another apply",
    )
    host = data["host"]
    disjoint(data["roles"][role]["target"] for role in ROLES)
    allowed = os.sched_getaffinity(host["init"])
    for role in ROLES:
        entry = data["roles"][role]
        check(cpus(entry["target"]) <= allowed, "container allowed CPUs changed")
        live = scan(host, role, entry)
        for key, record in live.items():
            before, hot = desired(entry, key, record, "original")
            check(hot or before == record["mask"], "baseline changed; take fresh snapshot")
            if hot:
                entry["threads"][key] = record
    data["mode"] = "binding"
    save(path, data)
    try:
        result = inspect_all(data, "bound", True)
        check(result["ok"], str(result["errors"]))
        result = inspect_all(data, "bound")
        check(result["ok"], "bound verification failed")
        data["mode"] = "bound"
        save(path, data)
        return result
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 回退涵盖所有写入异常
        failure = {"ok": False, "apply_error": str(exc) or type(exc).__name__}
        try:
            failure["rollback"] = rollback(path, data)
        except (Exception, KeyboardInterrupt) as restore_error:  # noqa: BLE001 保留最初失败原因
            failure["rollback_error"] = str(restore_error)
        return failure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("snapshot", "apply", "verify", "restore"):
        p = sub.add_parser(action)
        p.add_argument("--state", required=True, type=Path)
        if action == "snapshot":
            p.add_argument("--container", required=True)
            p.add_argument("--pids", required=True, nargs=5, type=int)
            p.add_argument("--cpus", required=True, nargs=5)
        if action == "verify":
            p.add_argument("--expect", choices=["original", "bound"], required=True)
    args = parser.parse_args()

    def interrupt(*_):
        raise KeyboardInterrupt

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    fd = os.open(args.state.parent, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = execute(args)
    finally:
        os.close(fd)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        subprocess.SubprocessError,
        KeyboardInterrupt,
    ) as error:
        print(json.dumps({"ok": False, "error": str(error) or type(error).__name__}))
        raise SystemExit(2) from None
