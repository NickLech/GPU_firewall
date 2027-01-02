// GPU, tuple space search: one thread per packet, everything in global memory.
#include <stdlib.h>
#include "../tuple.h"
#include "util.h"

// Runs on the GPU, once per thread. Each thread classifies ONE packet.
// All pointers here are device pointers.
__global__ void tssNaiveKernel(const Packet *packets, int nPackets, const Rule *rules,
                               const Tuple *tuples, int nTuples,
                               const int *slots, uint32_t nSlots, int *result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // The last block can have more threads than packets left
    if (i >= nPackets) return;

    // Same search as the CPU version: a few hash lookups instead of a loop over the rules
    Packet packet = packets[i];
    result[i] = tupleSearch(packet, rules, tuples, nTuples, slots, nSlots);
}

Times gpuTssNaive(const Input &in, int *result) {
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
    Tuple *d_tuples;
    int *d_slots;
    int *d_result;
    CHECK(cudaMalloc((void **)&d_packets, packetBytes));
    CHECK(cudaMalloc((void **)&d_rules, ruleBytes));
    CHECK(cudaMalloc((void **)&d_tuples, tupleBytes));
    CHECK(cudaMalloc((void **)&d_slots, slotBytes));
    CHECK(cudaMalloc((void **)&d_result, resultBytes));

    // The rules are still needed: the slots only hold their indexes
    CHECK(cudaMemcpy(d_rules, in.rules, ruleBytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_tuples, table.tuples, tupleBytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_slots, table.slots, slotBytes, cudaMemcpyHostToDevice));
    CHECK(cudaDeviceSynchronize());
    free(table.slots);

    // ---------- Timed section ----------

    double t0 = nowMs();
    CHECK(cudaMemcpy(d_packets, in.packets, packetBytes, cudaMemcpyHostToDevice));
    CHECK(cudaDeviceSynchronize());
    double t1 = nowMs();

    // Round up, so the last packets get a block too
    int nBlocks = (in.nPackets + in.blockSize - 1) / in.blockSize;
    tssNaiveKernel<<<nBlocks, in.blockSize>>>(d_packets, in.nPackets, d_rules,
                                              d_tuples, table.nTuples,
                                              d_slots, table.nSlots, d_result);
    CHECK(cudaGetLastError());
    // The launch returns immediately: without this sync, t2 would only time the launch
    CHECK(cudaDeviceSynchronize());
    double t2 = nowMs();

    CHECK(cudaMemcpy(result, d_result, resultBytes, cudaMemcpyDeviceToHost));
    double t3 = nowMs();

    t.copyIn = t1 - t0;
    t.kernel = t2 - t1;
    t.copyOut = t3 - t2;
    t.total = t.copyIn + t.kernel + t.copyOut;

    // ---------- Cleanup ----------

    CHECK(cudaFree(d_packets));
    CHECK(cudaFree(d_rules));
    CHECK(cudaFree(d_tuples));
    CHECK(cudaFree(d_slots));
    CHECK(cudaFree(d_result));

    return t;
}