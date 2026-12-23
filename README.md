# Smart-grid DDoS prototype (XDP + ML)

A small, demo-ready capstone prototype that mitigates DDoS traffic against a
smart-grid IoT endpoint. An eBPF/XDP program runs in the NIC fast path, counts
traffic, and enforces a source blocklist. A Python agent reads aggregate map
counters once per second, computes a 5-feature traffic vector, runs an anomaly
detector, and writes attacking source IPs back into the blocklist. A Streamlit
dashboard shows live PPS, the current verdict, blocked sources, and a comparison
of the three trained models. All runtime code runs inside an Ubuntu 22.04 ARM64
VM; the Mac is only used to edit code and view the dashboard.

## 1. Mac + VM setup

1. Install [UTM](https://mac.getutm.app/) on the Mac.
2. Create an Ubuntu 22.04 ARM64 VM with a virtio-net interface.
3. Add a UTM port forward: host port `8501` -> guest port `8501`.
4. Inside the VM install the toolchain:

```bash
sudo apt update
sudo apt install -y clang llvm libbpf-dev bpftool python3-pip python3-bpfcc \
                    iptables iproute2 sysstat
```

The prototype uses the libbpf-style maps in the C file, loads the compiled
object with `iproute2`, and reads maps with `bpftool`. `python3-bpfcc` is
installed as part of the standard eBPF toolchain but is not required by the
agent (BCC's loader expects BCC-style source maps, not this libbpf object).

## 2. Verify XDP support

```bash
sudo bpftool feature probe | grep xdp
```

You want to see XDP support. Native XDP on virtio-net is driver/kernel
dependent; if it is unavailable the agent automatically falls back to generic
XDP and prints a visible warning. Generic mode works, but its numbers are not
line-rate.

## 3. Install Python dependencies and train

```bash
python3 -m pip install -r requirements.txt
python3 train.py --model all        # writes model.joblib, autoencoder.joblib, xgboost_model.json
```

## 4. Quickstart

```bash
make -C xdp
sudo python3 agent.py &
streamlit run dashboard.py
```

Open <http://localhost:8501> on the Mac. The agent defaults to `--iface lo`, so
the whole demo works in one VM with generic XDP on loopback. To use native XDP
on `eth0`, run traffic from a second machine and start the agent with
`--iface eth0` (see Limitations).

## 5. Demo flow

Terminal 1 (VM):

```bash
sudo python3 agent.py
```

Terminal 2 (VM):

```bash
streamlit run dashboard.py
```

Mac browser: <http://localhost:8501>

Then run, one at a time:

```bash
# 1. Normal meter traffic: status NORMAL, PPS steady around 1-2.5k
sudo python3 traffic.py --mode normal --duration 30

# 2. Legitimate evening burst: PPS rises to ~4-5k, status STAYS NORMAL
sudo python3 traffic.py --mode spike  --duration 20

# 3. SYN flood: status flips to ATTACK within ~1-2s, top sources are blocked,
#    and attack PPS drops as the fast path discards those sources
sudo python3 traffic.py --mode attack --duration 30

# 4. Back to normal: status returns to NORMAL
sudo python3 traffic.py --mode normal --duration 15
```

The spike uses the same normal packet profile (UDP, 300-400 bytes, known
sources) and only raises the volume. The attack uses 64-byte TCP SYNs from a
small set of spoofed sources. This is the key lesson: volume alone is not an
attack; volume plus an abnormal packet profile is.

## 6. Model comparison

```bash
python3 train.py --model all
python3 compare.py
sudo python3 agent.py --model iforest        # or autoencoder, or xgboost
streamlit run dashboard.py
```

`compare.py` trains all three models on exactly the same deterministic 80/20
split and evaluates them with the same 5 features and the same metric function.
Isolation Forest and the Autoencoder are unsupervised: they see only normal +
evening-spike rows during training. XGBoost is supervised: it sees all labeled
rows, including attacks. The table in `results/model_comparison.csv` is the
source of truth for the report; `results/feature_importance.csv` explains the
XGBoost decisions. The dashboard's second tab displays both.

## 7. Limitations (honest notes)

* **VM, not line-rate.** UTM/Lima networking and generic XDP mean the numbers
  from `bench.sh` are relative, not throughput claims. The script prints this
  warning itself.
* **Generic XDP fallback.** Native XDP on virtio-net may be unavailable. The
  agent tries native first and falls back to generic with a warning.
* **Single-VM traffic path.** XDP only sees ingress. The defaults use `lo` so
  the demo is self-contained. For a native `eth0` demo, run `traffic.py` on a
  second host/VM with `--iface eth0 --dst <vm-ip>`.
* **Synthetic training data.** The detector is trained on synthetic one-second
  aggregates, not production smart-meter traffic. The live generator is scaled
  to VM rates: the spike is ~4-5k pps rather than the synthetic 8-20k range.
* **Isolation Forest misses the FP target on this split.** In the current
  deterministic run it detects 100% of attacks but has a 7.5% false-positive
  rate (target <5%). The autoencoder is 4.95% and XGBoost is 0%. This is
  reported as-is rather than tuned on the test set.
* **One server, IPv4 only.** No multi-server mesh, IPv6, database, auth, or
  hardware offload. Those are intentionally out of scope.
* **Loopback SYN checksum trick.** `traffic.py` gives SYN packets a deliberately
  invalid TCP checksum so the local kernel does not answer every spoofed SYN
  with a RST. The IP header stays valid for iptables; XDP does not validate
  checksums, so counting and blocking are unaffected.
