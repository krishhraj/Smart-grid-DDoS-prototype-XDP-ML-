// xdp_filter.c — fast path for the smart-grid DDoS prototype.
//
// Runs in the NIC driver before sk_buff allocation. It counts aggregate
// traffic, records per-source packet counts, and drops packets from sources
// placed in the blocklist by agent.py.
//
// Design notes:
//   * Only aggregate counters cross into user space (no per-packet streaming).
//   * Every pointer dereference is bounds-checked against data_end.
//   * There are no loops with variable bounds and no dynamic memory.
//   * One static fallback rule covers the first seconds of an attack, before
//     the ML loop has had time to react.

#include <linux/bpf.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_endian.h>
#include <linux/if_ether.h>
#include <linux/ip.h>
#include <linux/tcp.h>
#include <linux/udp.h>

// Stats array indices. Keep this order — agent.py depends on it.
enum {
    TOTAL_PKTS = 0,
    TOTAL_BYTES = 1,
    SYN_PKTS = 2,
    UDP_PKTS = 3,
    DROPPED_PKTS = 4,
    PASSED_PKTS = 5,
};

// src IPv4 (network byte order) -> packet count
struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __type(key, __u32);
    __type(value, __u64);
    __uint(max_entries, 50000);
} per_source SEC(".maps");

// index 0..5 -> counter; see enum above
struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __type(key, __u32);
    __type(value, __u64);
    __uint(max_entries, 6);
} stats SEC(".maps");

// src IPv4 -> expiry timestamp in ns (bpf_ktime_get_ns() domain)
struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __type(key, __u32);
    __type(value, __u64);
    __uint(max_entries, 5000);
} blocklist SEC(".maps");

static __always_inline void add_stat(__u32 index, __u64 amount)
{
    __u64 *value = bpf_map_lookup_elem(&stats, &index);
    if (value)
        __sync_fetch_and_add(value, amount);
}

static __always_inline int pass_packet(void)
{
    add_stat(PASSED_PKTS, 1);
    return XDP_PASS;
}

SEC("xdp")
int xdp_filter_prog(struct xdp_md *ctx)
{
    void *data = (void *)(long)ctx->data;
    void *data_end = (void *)(long)ctx->data_end;

    struct ethhdr *eth = data;
    if ((void *)(eth + 1) > data_end)
        return pass_packet();
    if (eth->h_proto != bpf_htons(ETH_P_IP))
        return pass_packet();

    struct iphdr *iph = (void *)(eth + 1);
    if ((void *)(iph + 1) > data_end)
        return pass_packet();
    if (iph->version != 4 || iph->ihl < 5)
        return pass_packet();

    __u32 ip_header_len = (__u32)iph->ihl * 4;
    if ((void *)iph + ip_header_len > data_end)
        return pass_packet();

    __u32 src_ip = iph->saddr;
    __u64 now = bpf_ktime_get_ns();

    // Blocklist lookup. Expired entries are removed on the next packet.
    __u64 *expiry = bpf_map_lookup_elem(&blocklist, &src_ip);
    if (expiry) {
        if (now < *expiry) {
            add_stat(DROPPED_PKTS, 1);
            return XDP_DROP;
        }
        bpf_map_delete_elem(&blocklist, &src_ip);
    }

    // Parse the L4 header only to classify TCP vs UDP.
    struct tcphdr *tcp = 0;
    struct udphdr *udp = 0;

    if (iph->protocol == IPPROTO_TCP) {
        tcp = (void *)iph + ip_header_len;
        if ((void *)(tcp + 1) > data_end)
            return pass_packet();
    } else if (iph->protocol == IPPROTO_UDP) {
        udp = (void *)iph + ip_header_len;
        if ((void *)(udp + 1) > data_end)
            return pass_packet();
    } else {
        return pass_packet(); // ICMP and other protocols are not modelled
    }

    // Static fallback: a TCP packet with an IP total length below the
    // minimum 40-byte IPv4+TCP header is malformed/tiny-packet flood traffic.
    if (tcp && bpf_ntohs(iph->tot_len) < 40) {
        add_stat(DROPPED_PKTS, 1);
        return XDP_DROP;
    }

    // Per-source counter (atomic because all CPUs share the map).
    __u64 *count = bpf_map_lookup_elem(&per_source, &src_ip);
    if (count) {
        __sync_fetch_and_add(count, 1);
    } else {
        __u64 one = 1;
        bpf_map_update_elem(&per_source, &src_ip, &one, BPF_NOEXIST);
    }

    __u64 packet_len = (__u64)((char *)data_end - (char *)data);

    add_stat(TOTAL_PKTS, 1);
    add_stat(TOTAL_BYTES, packet_len);
    if (udp)
        add_stat(UDP_PKTS, 1);

    if (tcp) {
        // TCP flags live at byte 13 of the TCP header. Read the byte directly
        // so the check is independent of bitfield endianness.
        __u8 *flags = (__u8 *)tcp + 13;
        if ((void *)(flags + 1) <= data_end && (*flags & 0x02))
            add_stat(SYN_PKTS, 1);
    }

    return pass_packet();
}

char _license[] SEC("license") = "GPL";
