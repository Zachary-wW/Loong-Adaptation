"""Observe idle NVIDIA GPUs locally or in an operator-selected Kubernetes scope."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time


def query(command):
    return subprocess.run(command, check=True, timeout=20, capture_output=True, text=True).stdout


def workers(namespace, selector, resource):
    """Only inspect ready, explicitly GPU-backed containers in the supplied scope."""
    prefix = ["kubectl", "--namespace", namespace]
    pods = json.loads(query([*prefix, "get", "pods", "-l", selector, "-o", "json"]))
    for pod in pods["items"]:
        meta, status = pod["metadata"], pod["status"]
        if meta.get("deletionTimestamp") or status.get("phase") != "Running":
            continue
        ready = {c["name"]: c["containerID"] for c in status.get("containerStatuses", [])
                 if c.get("ready") and c.get("containerID") and "running" in c.get("state", {})}
        for container in pod["spec"]["containers"]:
            name = container["name"]
            spec = container.get("resources", {})
            count = int(spec.get("limits", {}).get(resource, spec.get("requests", {}).get(resource, 0)))
            if name in ready and count > 0:
                identity = (meta["name"], meta["uid"], name, ready[name], count)
                yield identity, [*prefix, "exec", meta["name"], "-c", name, "--"]


def snapshot(prefix):
    def smi(option):
        return query([*prefix, "nvidia-smi", option, "--format=csv,noheader,nounits"])

    rows = smi("--query-gpu=index,uuid,memory.used,memory.free,memory.total,utilization.gpu")
    apps = smi("--query-compute-apps=gpu_uuid,pid")
    devices = {}
    seen = set()
    for row in rows.splitlines():
        index, uid, used, free, total, util = map(str.strip, row.split(","))
        index, used, free, total, util = map(int, (index, used, free, total, util))
        if (index < 0 or not uid.startswith("GPU-") or len(uid) <= 4 or index in devices or uid in seen
                or total <= 0 or not 0 <= used <= total or not 0 <= free <= total or not 0 <= util <= 100):
            raise ValueError("invalid GPU inventory")
        seen.add(uid)
        devices[index] = (uid, total, free, util)
    busy = set()
    for row in apps.splitlines():
        if not row.strip() or row.strip().lower() == "no running processes found":
            continue
        uid, pid = map(str.strip, row.split(","))
        if uid not in seen or not pid.isdigit() or int(pid) <= 0:
            raise ValueError("unknown compute process")
        busy.add(uid)
    return {i: (uid, total, free) for i, (uid, total, free, util) in devices.items()
            if util == 0 and uid not in busy and free > 0}, len(devices)


def validate_allocation(record):
    """Validate the saved multi-sample observation without querying any device."""
    if not isinstance(record, dict) or record.get("status") != "available":
        raise ValueError("no available GPU allocation")
    devices, uuids = record.get("devices"), record.get("uuids")
    minimum, free = record.get("min_free_memory_mib"), record.get("observed_free_mib")
    samples = record.get("samples")
    if (not isinstance(devices, list) or not devices
            or any(type(i) is not int or i < 0 for i in devices) or len(set(devices)) != len(devices)
            or not isinstance(uuids, list) or len(uuids) != len(devices)
            or any(not isinstance(uid, str) or not uid.startswith("GPU-") or len(uid) <= 4 for uid in uuids)
            or len(set(uuids)) != len(uuids)):
        raise ValueError("inconsistent GPU identities in discovery record")
    if (type(samples) is not int or samples < 2 or type(minimum) is not int or minimum <= 0
            or not isinstance(free, list) or len(free) != len(devices)
            or any(type(n) is not int or n < minimum for n in free)):
        raise ValueError("insufficient free memory evidence in discovery record")
    peak, margin = record.get("peak_mib"), record.get("margin_mib", 0)
    if (type(margin) is not int or margin < 0 or (peak is None and margin)
            or (peak is not None and (type(peak) is not int or peak <= 0 or peak + margin != minimum))):
        raise ValueError("memory floor differs from peak plus margin")
    return devices, uuids, minimum


def discover(args):
    floor = args.min_free_memory_mib
    if args.peak_mib is not None:
        floor = args.peak_mib + args.margin_mib
    candidates = {}
    errors = 0
    for iteration in range(args.samples):
        if iteration:
            time.sleep(args.interval)
        current = {}
        targets = (workers(args.namespace, args.selector, args.resource_key)
                   if args.namespace else [(None, [])])
        for identity, prefix in targets:
            if iteration and identity not in candidates:
                continue
            try:
                devices, count = snapshot(prefix)
                if identity and count != identity[-1]:
                    raise ValueError("GPU count differs from container allocation")
                if identity is None and "CUDA_VISIBLE_DEVICES" in os.environ:
                    allowed = set(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
                    devices = {i: row for i, row in devices.items()
                               if str(i) in allowed or row[0] in allowed}
                retained = {}
                for i, (uid, total, free) in devices.items():
                    if iteration:
                        previous = candidates[identity].get(i)
                        if not previous or previous[:2] != (uid, total):
                            continue
                        free = min(free, previous[2])
                    if floor is None or free >= floor:
                        retained[i] = uid, total, free
                if len(retained) >= args.gpus:
                    current[identity] = retained
            except (OSError, subprocess.SubprocessError, ValueError):
                errors += 1
        candidates = current
        if not candidates:
            break
    result = {"status": "unavailable", "probe_errors": errors, "min_free_memory_mib": floor}
    best = ()
    for identity, devices in candidates.items():
        chosen = sorted(devices, key=lambda i: (-devices[i][2], i))[:args.gpus]
        score = tuple(devices[i][2] for i in reversed(chosen))
        if score > best:
            best = score
            result.update(status="available" if floor else "idle_only", devices=chosen,
                          uuids=[devices[i][0] for i in chosen], observed_free_mib=list(reversed(score)),
                          samples=args.samples, peak_mib=args.peak_mib, margin_mib=args.margin_mib)
            if identity:
                result.update(namespace=args.namespace, pod=identity[0], pod_uid=identity[1],
                              container=identity[2], container_id=identity[3])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--namespace")
    parser.add_argument("--selector")
    parser.add_argument("--resource-key", default="nvidia.com/gpu")
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--interval", type=float, default=2)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--min-free-memory-mib", type=int)
    group.add_argument("--peak-mib", type=int)
    parser.add_argument("--margin-mib", type=int, default=0)
    args = parser.parse_args(argv)
    if bool(args.namespace) != bool(args.selector) or args.namespace == "" or args.selector == "":
        parser.error("Kubernetes discovery requires both --namespace and --selector")
    if args.samples < 2 or args.gpus < 1 or not 0 < args.interval <= 3600:
        parser.error("require positive GPU count, at least two samples and a valid interval")
    if any(n is not None and n <= 0 for n in (args.peak_mib, args.min_free_memory_mib)):
        parser.error("memory must be positive")
    if args.margin_mib < 0 or (args.margin_mib and not args.peak_mib):
        parser.error("a nonnegative margin requires --peak-mib")
    try:
        result = discover(args)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        print(f"GPU discovery failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result))
    return 2 if result["status"] == "unavailable" else 0


if __name__ == "__main__":
    sys.exit(main())
