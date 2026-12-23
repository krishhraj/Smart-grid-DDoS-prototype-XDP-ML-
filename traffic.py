#!/usr/bin/env python3
"""Scapy traffic generator for the DDoS prototype.

Modes:
  normal  ~1,000-2,500 pps of 250-400 byte UDP from 100 spoofed sources
  spike   ~4,000-5,000 pps of 300-400 byte UDP from 200 spoofed sources
  attack  SYN flood at --rate pps from 5 spoofed sources, 64-byte packets

The rates are chosen to sit inside the synthetic training ranges for normal
and evening-spike traffic. The spike has a normal packet profile (UDP, normal
size, many known sources); only the volume rises.

For a single-VM demo use --iface lo --dst 127.0.0.1. XDP on lo runs in generic
mode, but the full detection/blocking path is identical to virtio-net. To test
native XDP, run this script from a second host and point --dst at the VM.
"""

import argparse
import random
import time
from ipaddress import IPv4Address

from scapy.all import Ether, IP, TCP, UDP, Raw, conf, getmacbyip

NORMAL_SOURCES = 100
SPIKE_SOURCES = 200
ATTACK_SOURCES = 5


def source_ips(count, iface, attack=False):
    """Spoofed sources that are safe to use on loopback or on a real NIC."""
    rng = random.Random(7 if not attack else 99)
    if iface == "lo":
        base = 0x7F010000 if attack else 0x7F000000  # 127.1.x.x / 127.0.0.x
        candidates = [str(IPv4Address(base + i)) for i in range(2, 255)]
    else:
        prefix = "198.51.100." if attack else "203.0.113."
        candidates = [prefix + str(i) for i in range(1, 255)]
    return rng.sample(candidates, count)


def build_packet(src, dst, payload_size, syn, iface, mac):
    if syn:
        packet = IP(src=src, dst=dst) / TCP(sport=1024, dport=80, flags="S")
        packet = packet / Raw(b"X" * 24)  # 20 IP + 20 TCP + 24 = 64 bytes
        # Leave a deliberately invalid TCP checksum: the kernel then discards
        # the spoofed SYN silently instead of answering every packet with a RST.
        # The IP header stays valid, so iptables can still match the packet in
        # bench.sh. XDP does not validate checksums, so it still counts/blocks.
        packet[TCP].chksum = 0x1234
    else:
        packet = IP(src=src, dst=dst) / UDP(sport=1024, dport=9999)
        packet = packet / Raw(b"X" * payload_size)

    if iface == "lo":
        return packet
    return Ether(dst=mac) / packet


def run(sources, rates, packets, duration, sock):
    """Send each source at its own rate; aggregate pps is sum(rates)."""
    start = time.monotonic()
    end = start + duration
    next_due = [start] * len(sources)
    sent = 0

    try:
        while time.monotonic() < end:
            now = time.monotonic()
            sent_this_pass = False
            for index in range(len(sources)):
                if next_due[index] <= now:
                    sock.send(packets[index])
                    sent += 1
                    next_due[index] = time.monotonic() + 1.0 / rates[index]
                    sent_this_pass = True
            if not sent_this_pass:
                wait = min(next_due) - time.monotonic()
                if wait > 0:
                    time.sleep(min(wait, 0.002))
    finally:
        sock.close()

    elapsed = max(1e-6, time.monotonic() - start)
    return sent, elapsed


def main():
    parser = argparse.ArgumentParser(description="Generate demo traffic")
    parser.add_argument("--mode", required=True, choices=["normal", "spike", "attack"])
    parser.add_argument("--iface", default="lo", help="interface (default: lo)")
    parser.add_argument("--dst", default="127.0.0.1", help="target IP")
    parser.add_argument("--duration", type=int, default=30, help="seconds")
    parser.add_argument("--rate", type=int, default=5000, help="attack pps only")
    args = parser.parse_args()

    rng = random.Random(42)

    if args.mode == "normal":
        sources = source_ips(NORMAL_SOURCES, args.iface)
        rates = [rng.uniform(10, 25) for _ in sources]
        sizes = [rng.randint(250, 400) for _ in sources]
        syn = False
    elif args.mode == "spike":
        sources = source_ips(SPIKE_SOURCES, args.iface)
        rates = [rng.uniform(20, 25) for _ in sources]
        sizes = [rng.randint(300, 400) for _ in sources]
        syn = False
    else:
        sources = source_ips(ATTACK_SOURCES, args.iface, attack=True)
        rates = [args.rate / ATTACK_SOURCES] * ATTACK_SOURCES
        sizes = [24] * ATTACK_SOURCES
        syn = True

    target_pps = sum(rates)
    print(
        f"[{args.mode}] iface={args.iface} dst={args.dst} "
        f"duration={args.duration}s sources={len(sources)} "
        f"target_pps={target_pps:.0f}"
    )

    mac = None
    if args.iface != "lo":
        mac = getmacbyip(args.dst) or "ff:ff:ff:ff:ff:ff"

    packets = [
        build_packet(src, args.dst, size, syn, args.iface, mac)
        for src, size in zip(sources, sizes)
    ]

    try:
        if args.iface == "lo":
            sock = conf.L3socket(iface=args.iface)
        else:
            sock = conf.L2socket(iface=args.iface)
        sent, elapsed = run(sources, rates, packets, args.duration, sock)
    except PermissionError:
        raise SystemExit("raw sockets need root: sudo python3 traffic.py ...")

    print(
        f"[{args.mode}] done: sent {sent} packets in {elapsed:.1f}s "
        f"({sent / elapsed:.0f} pps)"
    )


if __name__ == "__main__":
    main()
