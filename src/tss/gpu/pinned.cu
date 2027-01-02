// GPU, tuple space search: same as gpu-tss-naive, but the host memory is pinned.
#include <stdlib.h>
#include "../tuple.h"
#include "util.h"

Times gpuTssPinned(const Input &in, int *result) {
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

    // Pinning is slow, so it stays out of the timings
    CHECK(cudaHostRegister((void *)in.packets, packetBytes, cudaHostRegisterDefault));
    CHECK(cudaHostRegister(result, resultBytes, cudaHostRegisterDefault));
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

    // main.cu calls this function 5 times: pinning the same memory twice fails
    CHECK(cudaHostUnregister((void *)in.packets));
    CHECK(cudaHostUnregister(result));
    CHECK(cudaFree(d_packets));
    CHECK(cudaFree(d_rules));
    CHECK(cudaFree(d_tuples));
    CHECK(cudaFree(d_slots));
    CHECK(cudaFree(d_result));

    return t;
}