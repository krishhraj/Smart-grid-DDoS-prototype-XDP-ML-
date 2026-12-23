#!/usr/bin/env bash
# Compare iptables vs XDP under the same 10-second SYN flood.
# Usage: sudo ./bench.sh [iface] [dst] [rate]
set -euo pipefail

IFACE=${1:-lo}
DST=${2:-127.0.0.1}
RATE=${3:-5000}
DURATION=10
ATTACK_RANGE=$([ "$IFACE" = "lo" ] && echo "127.1.0.0/16" || echo "198.51.100.0/24")
AGENT_PID=""

[ "$(id -u)" -eq 0 ] || { echo "bench.sh must run as root (sudo)"; exit 1; }

cleanup() {
    [ -n "$AGENT_PID" ] && kill "$AGENT_PID" 2>/dev/null || true
    ip link set dev "$IFACE" xdp off 2>/dev/null || true
    iptables -D INPUT -s "$ATTACK_RANGE" -j DROP 2>/dev/null || true
}
trap cleanup EXIT

cpu_times() { awk '/^cpu /{print $2+$3+$4, $5}' /proc/stat; }
rx_packets() { awk -v i="$IFACE:" '$1==i{print $3}' /proc/net/dev; }

run_case() {
    local label="$1" before_cpu after_cpu before_rx after_rx
    local b1 i1 b2 i2 packets pps cpu legit="no"

    before_cpu=$(cpu_times); before_rx=$(rx_packets)
    python3 traffic.py --mode attack --iface "$IFACE" --dst "$DST" \
        --rate "$RATE" --duration "$DURATION" >/dev/null 2>&1 &
    local load=$!

    sleep 2
    if ping -c 5 -i 0.2 -W 1 "$DST" >/dev/null 2>&1; then legit="yes"; fi
    wait "$load"

    after_cpu=$(cpu_times); after_rx=$(rx_packets)
    read -r b1 i1 <<<"$before_cpu"
    read -r b2 i2 <<<"$after_cpu"
    cpu=$(awk -v b1="$b1" -v i1="$i1" -v b2="$b2" -v i2="$i2" \
        'BEGIN{t=(b2+i2)-(b1+i1); if(t<=0)t=1; printf "%.1f", 100*(b2-b1)/t}')
    packets=$(( after_rx - before_rx ))
    pps=$(awk -v p="$packets" -v d="$DURATION" 'BEGIN{printf "%.0f", p/d}')

    printf "%-12s | %-7s | %-12s | %s\n" "$label" "$cpu" "$pps" "$legit"
}

printf "%-12s | %-7s | %-12s | %s\n" "setup" "CPU %" "pps recv" "legit traffic"
printf -- "-----------------------------------------------------------------\n"

# Case 1: XDP detached, iptables drops the spoofed attack range.
ip link set dev "$IFACE" xdp off 2>/dev/null || true
iptables -I INPUT -s "$ATTACK_RANGE" -j DROP
run_case "iptables"
iptables -D INPUT -s "$ATTACK_RANGE" -j DROP

# Case 2: XDP attached (agent + ML blocklist), iptables flushed.
python3 agent.py --iface "$IFACE" --model iforest >/tmp/ddos-agent.log 2>&1 &
AGENT_PID=$!
for _ in $(seq 1 10); do
    grep -q "XDP attached" /tmp/ddos-agent.log 2>/dev/null && break
    sleep 1
done
if ! grep -q "XDP attached" /tmp/ddos-agent.log 2>/dev/null; then
    echo "XDP did not attach; see /tmp/ddos-agent.log"
    exit 1
fi
run_case "XDP"
kill "$AGENT_PID" 2>/dev/null || true
wait "$AGENT_PID" 2>/dev/null || true
AGENT_PID=""
ip link set dev "$IFACE" xdp off 2>/dev/null || true

printf "\nWARNING: these numbers come from a VM and are relative, not line-rate.\n"
