// GPU, tuple space search: tuples in constant memory, packets split among streams.
#include <stdlib.h>
#include <algorithm>
#include "../tuple.h"
#include "util.h"

#ifndef N_STREAMS
#define N_STREAMS 8
#endif

// Same as in constant.cu: c_tuples is static, so each file fills its own copy
static __constant__ Tuple c_tuples[MAX_TUPLES];

// Runs on the GPU, once per thread. Each thread classifies ONE packet.
// All pointers here are device pointers.
__global__ void tssStreamsKernel(const Packet *packets, int nPackets, const Rule *rules,
                                 int nTuples, const int *slots, uint32_t nSlots, int *result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // The last block can have more threads than packets left
    if (i >= nPackets) return;

    // Same search as the CPU version: a few hash lookups instead of a loop over the rules
    Packet packet = packets[i];
    result[i] = tupleSearch(packet, rules, c_tuples, nTuples, slots, nSlots);
}

Times gpuTssStreams(const Input &in, int *result) {
    Times t = {0, 0, 0, 0};

    // ---------- Setup (not timed) ----------

    // The hash table is built on the CPU, then copied to the GPU
    TupleTable table;
    if (!buildTuples(in.rules, in.nRules, table)) return t;

    size_t packetBytes = in.nPackets * sizeof(Packet);
    size_t ruleBytes = in.nRules * sizeof(Rule);
    size_t tupleBytes = table.nTuples * sizeof(Tuple);
    size_t slotBytes = table.nSlots * sizeof(int);
    size_t resultBytes = in.nPackets * sizeof(int);

    Packet *d_packets;
    Rule *d_rules;
    int *d_slots;
    int *d_result;
    CHECK(cudaMalloc((void **)&d_packets, packetBytes));
    CHECK(cudaMalloc((void **)&d_rules, ruleBytes));
    CHECK(cudaMalloc((void **)&d_slots, slotBytes));
    CHECK(cudaMalloc((void **)&d_result, resultBytes));

    // The rules are still needed: the slots only hold their indexes
    CHECK(cudaMemcpy(d_rules, in.rules, ruleBytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpyToSymbol(c_tuples, table.tuples, tupleBytes));
    CHECK(cudaMemcpy(d_slots, table.slots, slotBytes, cudaMemcpyHostToDevice));

    // cudaMemcpyAsync needs pinned memory to be really asynchronous
    CHECK(cudaHostRegister((void *)in.packets, packetBytes, cudaHostRegisterDefault));
    CHECK(cudaHostRegister(result, resultBytes, cudaHostRegisterDefault));

    cudaStream_t stream[N_STREAMS];
    for (int k = 0; k < N_STREAMS; k++) CHECK(cudaStreamCreate(&stream[k]));
    CHECK(cudaDeviceSynchronize());
    free(table.slots);

    // Packets per stream, rounded up
    int chunk = (in.nPackets + N_STREAMS - 1) / N_STREAMS;

    // ---------- Timed section ----------

    double t0 = nowMs();
    for (int k = 0; k < N_STREAMS; k++) {
        int off = k * chunk;
        // The last chunk can be shorter, or empty with very few packets
        int n = std::min(chunk, in.nPackets - off);
        if (n <= 0) break;
        int nBlocks = (n + in.blockSize - 1) / in.blockSize;

        // Within a stream these run in order, different streams can overlap
        CHECK(cudaMemcpyAsync(d_packets + off, in.packets + off, n * sizeof(Packet),
                              cudaMemcpyHostToDevice, stream[k]));
        // Each chunk has its own packets and results, but they all use the same table
        tssStreamsKernel<<<nBlocks, in.blockSize, 0, stream[k]>>>(d_packets + off, n, d_rules,
                                                                  table.nTuples, d_slots,
                                                                  table.nSlots, d_result + off);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpyAsync(result + off, d_result + off, n * sizeof(int),
                              cudaMemcpyDeviceToHost, stream[k]));
    }
    // Wait for all the streams
    CHECK(cudaDeviceSynchronize());
    double t1 = nowMs();

    // The phases overlap, so only the total makes sense
    t.total = t1 - t0;

    // ---------- Cleanup ----------

    for (int k = 0; k < N_STREAMS; k++) CHECK(cudaStreamDestroy(stream[k]));
    CHECK(cudaHostUnregister((void *)in.packets));
    CHECK(cudaHostUnregister(result));
    CHECK(cudaFree(d_packets));
    CHECK(cudaFree(d_rules));
    CHECK(cudaFree(d_slots));
    CHECK(cudaFree(d_result));

    return t;
}