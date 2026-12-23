#!/usr/bin/env python3
"""User-space control loop for the XDP DDoS prototype.

One tick per second:
  1. read aggregate counters from the BPF maps (via bpftool),
  2. turn the deltas into the shared 5-feature vector,
  3. run the selected anomaly detector,
  4. write the top sources into the blocklist if an attack is detected,
  5. append one row to logs/timeseries.csv and logs/events.csv.

The program is loaded from xdp/xdp_filter.o with iproute2 (libbpf). We use
bpftool for map access so that the agent works with the standard libbpf-style
maps used by the XDP program; no BCC source rewriting is involved.
"""

import argparse
import csv
import os
import re
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

FEATURE_NAMES = [
    "pps_total",
    "pps_max_source",
    "syn_ratio",
    "avg_pkt_size",
    "distinct_sources",
]

XDP_OBJECT = "xdp/xdp_filter.o"
BLOCK_SECONDS = 60
# Never block the local host address: on the loopback demo it can appear as
# the source of kernel-generated replies (RST/ICMP), not attack traffic.
NEVER_BLOCK = {"127.0.0.1"}

TIMESERIES_HEADER = [
    "timestamp", "pps_total", "pps_max_source", "syn_ratio",
    "avg_pkt_size", "distinct_sources", "verdict",
]
EVENTS_HEADER = ["timestamp", "verdict", "anomaly_score", "blocked_ips"]

_MAP_LINE = re.compile(r"key:\s*([0-9a-fA-Fx\s]+?)\s+value:\s*([0-9a-fA-Fx\s]+)")


def _run(command):
    return subprocess.run(command, capture_output=True, text=True)


def load_xdp(iface):
    """Attach xdp_filter.o, preferring native mode and falling back to generic."""
    if not os.path.exists(XDP_OBJECT):
        sys.exit(f"{XDP_OBJECT} not found. Run: make -C xdp")

    # Remove a stale program from an earlier run; the agent owns this interface.
    _run(["ip", "link", "set", "dev", iface, "xdp", "off"])

    errors = []
    for mode, flag in (("native", "xdpdrv"), ("generic", "xdpgeneric")):
        result = _run(
            ["ip", "link", "set", "dev", iface, flag, "obj", XDP_OBJECT, "sec", "xdp"]
        )
        if result.returncode == 0:
            print(f"XDP attached ({mode})")
            if mode == "generic":
                print("WARNING: generic XDP in use; benchmarks are NOT line-rate.")
            return mode
        errors.append(result.stderr.strip())

    sys.exit("Could not attach XDP:\n" + "\n".join(errors))


def detach_xdp(iface):
    _run(["ip", "link", "set", "dev", iface, "xdp", "off"])


def _hex_bytes(text):
    """Parse bpftool's space-separated hex bytes."""
    output = bytearray()
    for token in text.split():
        token = token[2:] if token.lower().startswith("0x") else token
        if len(token) % 2:
            token = "0" + token
        output.extend(bytes.fromhex(token))
    return bytes(output)


def _dump_map(name):
    result = _run(["bpftool", "map", "dump", "name", name])
    if result.returncode != 0:
        raise RuntimeError(f"bpftool could not dump {name}: {result.stderr.strip()}")
    entries = []
    for line in result.stdout.splitlines():
        match = _MAP_LINE.search(line)
        if match:
            entries.append((_hex_bytes(match.group(1)), _hex_bytes(match.group(2))))
    return entries


def read_maps():
    """Return {'stats': [6 counters], 'per_source': {ip: count}}."""
    stats = [0] * 6
    for key, value in _dump_map("stats"):
        if len(key) >= 4 and len(value) >= 8:
            index = int.from_bytes(key[:4], "little")
            if 0 <= index < len(stats):
                stats[index] = int.from_bytes(value[:8], "little")

    per_source = {}
    for key, value in _dump_map("per_source"):
        if len(key) >= 4 and len(value) >= 8:
            per_source[socket.inet_ntoa(key[:4])] = int.from_bytes(value[:8], "little")

    return {"stats": stats, "per_source": per_source}


def compute_features(previous, current, dt):
    """Exact shared feature vector, in the documented order."""
    dt = max(float(dt), 1e-6)
    old, new = previous["stats"], current["stats"]

    total_delta = max(0, new[0] - old[0])
    pps_total = total_delta / dt

    pps_max_source = 0.0
    distinct_sources = 0
    for ip, count in current["per_source"].items():
        delta = count - previous["per_source"].get(ip, 0)
        if delta > 0:
            distinct_sources += 1
            pps_max_source = max(pps_max_source, delta / dt)

    syn_delta = max(0, new[2] - old[2])
    bytes_delta = max(0, new[1] - old[1])

    return np.array(
        [
            pps_total,
            pps_max_source,
            syn_delta / max(1, total_delta),
            bytes_delta / max(1, total_delta),
            float(distinct_sources),
        ],
        dtype=float,
    )


def top_sources(previous, current, dt, count=3):
    ranked = []
    for ip, total in current["per_source"].items():
        delta = total - previous["per_source"].get(ip, 0)
        if delta > 0 and ip not in NEVER_BLOCK:
            ranked.append((delta / max(dt, 1e-6), ip))
    ranked.sort(reverse=True)
    return [ip for _, ip in ranked[:count]]


def block_ip(ip, seconds=BLOCK_SECONDS):
    """Write src_ip -> now + seconds into the blocklist map.

    bpf_ktime_get_ns() uses CLOCK_MONOTONIC, which is the same clock as
    Python's time.monotonic_ns() on Linux.
    """
    key = socket.inet_aton(ip)
    expiry = time.monotonic_ns() + seconds * 1_000_000_000
    value = expiry.to_bytes(8, "little", signed=False)
    result = _run(
        ["bpftool", "map", "update", "name", "blocklist",
         "key", *[str(byte) for byte in key],
         "value", *[str(byte) for byte in value]]
    )
    if result.returncode != 0:
        print(f"WARNING: could not block {ip}: {result.stderr.strip()}")


def load_detector(name):
    """Load exactly one model and return a features -> (is_attack, score) callable."""
    if name == "iforest":
        path = "model.joblib"
        if not os.path.exists(path):
            sys.exit("model.joblib not found. Run: python3 train.py --model iforest")
        model = joblib.load(path)

        def detect(features):
            score = float(model.decision_function([features])[0])
            return score < 0, score

    elif name == "autoencoder":
        import autoencoder

        path = "autoencoder.joblib"
        if not os.path.exists(path):
            sys.exit("autoencoder.joblib not found. Run: python3 train.py --model autoencoder")
        model, threshold = autoencoder.load(path)

        def detect(features):
            is_attack, error = autoencoder.predict(model, threshold, features)
            return is_attack, error

    else:
        try:
            import xgboost_model
        except ImportError as exc:
            sys.exit(f"xgboost is not installed ({exc}). Run: pip install xgboost")

        path = "xgboost_model.json"
        if not os.path.exists(path):
            sys.exit("xgboost_model.json not found. Run: python3 train.py --model xgboost")
        model = xgboost_model.load(path)

        def detect(features):
            is_attack, probability = xgboost_model.predict(model, features)
            return is_attack, probability

    print(f"Agent running with model: {name}")
    return detect


def append_row(path, header, row):
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(header)
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="XDP DDoS mitigation agent")
    parser.add_argument("--iface", default="lo", help="interface (default: lo)")
    parser.add_argument(
        "--model",
        choices=["iforest", "autoencoder", "xgboost"],
        default="iforest",
        help="detector to load (default: iforest)",
    )
    args = parser.parse_args()

    if os.geteuid() != 0:
        sys.exit("agent.py needs root: sudo python3 agent.py")

    os.chdir(Path(__file__).resolve().parent)
    os.makedirs("logs", exist_ok=True)
    timeseries_path = os.path.join("logs", "timeseries.csv")
    events_path = os.path.join("logs", "events.csv")

    detect = load_detector(args.model)
    print("Map access: bpftool (libbpf object loaded by iproute2)")
    load_xdp(args.iface)

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)

    last_blocked = []
    try:
        previous = read_maps()
    except RuntimeError as exc:
        detach_xdp(args.iface)
        sys.exit(f"XDP attached but maps are not readable: {exc}")
    last_time = time.monotonic()
    print("Watching traffic (Ctrl-C to stop)...")

    try:
        while True:
            time.sleep(1.0)
            current = read_maps()
            now = time.monotonic()
            dt = now - last_time
            features = compute_features(previous, current, dt)

            old_stats, new_stats = previous["stats"], current["stats"]
            total_delta = max(0, new_stats[0] - old_stats[0])
            dropped_delta = max(0, new_stats[4] - old_stats[4])

            blocked_now = []
            if total_delta == 0 and dropped_delta == 0:
                # Idle interface: do not ask the model to score an empty vector.
                verdict, score = "NORMAL", 0.0
            else:
                is_attack, score = detect(features)
                verdict = "ATTACK" if is_attack else "NORMAL"
                if is_attack:
                    blocked_now = top_sources(previous, current, dt)
                    for ip in blocked_now:
                        block_ip(ip)
                    if blocked_now:
                        last_blocked = blocked_now

            # A blocklist hit means the fast path is actively dropping attack
            # traffic. Keep the demo status ATTACK while mitigation is active.
            if dropped_delta > 0:
                verdict = "ATTACK"
                if not blocked_now:
                    blocked_now = last_blocked[:3]

            timestamp = datetime.now().isoformat(timespec="seconds")
            append_row(
                timeseries_path,
                TIMESERIES_HEADER,
                [
                    timestamp,
                    f"{features[0]:.2f}",
                    f"{features[1]:.2f}",
                    f"{features[2]:.4f}",
                    f"{features[3]:.2f}",
                    f"{features[4]:.0f}",
                    verdict,
                ],
            )
            append_row(
                events_path,
                EVENTS_HEADER,
                [timestamp, verdict, f"{score:.6f}", ";".join(blocked_now)],
            )

            print(
                f"{timestamp} pps={features[0]:8.1f} max_src={features[1]:8.1f} "
                f"syn={features[2]:.2f} verdict={verdict} "
                f"blocked={','.join(blocked_now) or '-'}"
            )

            previous = current
            last_time = now

    except KeyboardInterrupt:
        print("\nStopping agent...")
    finally:
        detach_xdp(args.iface)
        print("XDP detached.")


if __name__ == "__main__":
    main()
