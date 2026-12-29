// GPU: packets are split in chunks, copies and kernels of different chunks overlap.
#include <algorithm>
#include "classifier.h"
#include "util.h"

#ifndef N_STREAMS
#define N_STREAMS 8
#endif

Times gpuStreams(const Input &in, int *result) {
    Times t = {0, 0, 0, 0};

    // ---------- Setup (not timed) ----------

    size_t packetBytes = in.nPackets * sizeof(Packet);
    size_t ruleBytes = in.nRules * sizeof(Rule);
    size_t resultBytes = in.nPackets * sizeof(int);

    Packet *d_packets;
    Rule *d_rules;
    int *d_result;
    CHECK(cudaMalloc((void **)&d_packets, packetBytes));
    CHECK(cudaMalloc((void **)&d_rules, ruleBytes));
    CHECK(cudaMalloc((void **)&d_result, resultBytes));
    CHECK(cudaMemcpy(d_rules, in.rules, ruleBytes, cudaMemcpyHostToDevice));

    // cudaMemcpyAsync needs pinned memory to be really asynchronous
    CHECK(cudaHostRegister((void *)in.packets, packetBytes, cudaHostRegisterDefault));
    CHECK(cudaHostRegister(result, resultBytes, cudaHostRegisterDefault));

    cudaStream_t stream[N_STREAMS];
    for (int k = 0; k < N_STREAMS; k++) CHECK(cudaStreamCreate(&stream[k]));
    CHECK(cudaDeviceSynchronize());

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
        naiveKernel<<<nBlocks, in.blockSize, 0, stream[k]>>>(d_packets + off, n, d_rules,
                                                             in.nRules, d_result + off);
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
    CHECK(cudaFree(d_result));

    return t;
}