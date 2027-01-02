// Data types and the functions that main.cu connects.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

#define NO_MATCH -1

struct Packet {
    uint32_t src_ip, dst_ip;
    uint16_t src_port, dst_port;
    uint8_t proto;  // 6 = TCP, 17 = UDP
};

struct Rule {
    uint32_t src_ip, src_mask;
    uint32_t dst_ip, dst_mask;
    uint16_t src_port_lo, src_port_hi;  // inclusive
    uint16_t dst_port_lo, dst_port_hi;
    uint8_t proto;  // 0 = any
};

// Does packet p match rule r? Same code for CPU and GPU.
__host__ __device__ inline bool matches(const Packet &p, const Rule &r) {
    return (p.src_ip & r.src_mask) == r.src_ip &&
           (p.dst_ip & r.dst_mask) == r.dst_ip &&
           p.src_port >= r.src_port_lo && p.src_port <= r.src_port_hi &&
           p.dst_port >= r.dst_port_lo && p.dst_port <= r.dst_port_hi &&
           (r.proto == 0 || p.proto == r.proto);
}

// Input of every version.
struct Input {
    const Packet *packets;
    int nPackets;
    const Rule *rules;  // highest priority first
    int nRules;
    int blockSize;      // threads per block, GPU only
};

// Milliseconds. CPU versions only set total. total = 0 means not implemented.
struct Times {
    double copyIn, kernel, copyOut, total;
};

// common/data.cu
void loadPackets(Packet *packets, int nPackets);
void loadRules(Rule *rules, int nRules);

// The versions to compare, one per file. Each one writes to result[i] the index
// of the first rule matching packet i, or NO_MATCH.
Times cpuSingle(const Input &in, int *result);
Times cpuParallel(const Input &in, int *result);
Times gpuNaive(const Input &in, int *result);
Times gpuConstant(const Input &in, int *result);
Times gpuPinned(const Input &in, int *result);
Times gpuStreams(const Input &in, int *result);

Times cpuTssSingle(const Input &in, int *result);
Times cpuTssParallel(const Input &in, int *result);
Times gpuTssNaive(const Input &in, int *result);
Times gpuTssConstant(const Input &in, int *result);
Times gpuTssPinned(const Input &in, int *result);
Times gpuTssStreams(const Input &in, int *result);

// Defined in linear/gpu/naive.cu, also used by pinned.cu and streams.cu
__global__ void naiveKernel(const Packet *packets, int nPackets,
                            const Rule *rules, int nRules, int *result);
