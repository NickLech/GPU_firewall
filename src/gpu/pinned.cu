// GPU: same as naive, but the host memory is pinned, so the copies are faster.
#include "classifier.h"
#include "util.h"

Times gpuPinned(const Input &in, int *result) {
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

    // Pinning is slow, so it stays out of the timings
    CHECK(cudaHostRegister((void *)in.packets, packetBytes, cudaHostRegisterDefault));
    CHECK(cudaHostRegister(result, resultBytes, cudaHostRegisterDefault));
    CHECK(cudaDeviceSynchronize());

    // ---------- Timed section ----------

    double t0 = nowMs();
    CHECK(cudaMemcpy(d_packets, in.packets, packetBytes, cudaMemcpyHostToDevice));
    CHECK(cudaDeviceSynchronize());
    double t1 = nowMs();

    // Round up, so the last packets get a block too
    int nBlocks = (in.nPackets + in.blockSize - 1) / in.blockSize;
    naiveKernel<<<nBlocks, in.blockSize>>>(d_packets, in.nPackets, d_rules, in.nRules, d_result);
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
    CHECK(cudaFree(d_result));

    return t;
}