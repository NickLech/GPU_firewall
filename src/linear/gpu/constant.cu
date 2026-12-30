// GPU: same as naive, but the rules are in constant memory.
#include "classifier.h"
#include "util.h"

// Constant memory is limited to 64 KB and a Rule is 28 bytes: 2340 rules at most
#define MAX_CONST_RULES 2048
static __constant__ Rule c_rules[MAX_CONST_RULES];

// Runs on the GPU, once per thread. Each thread classifies ONE packet.
__global__ void constantKernel(const Packet *packets, int nPackets,
                               int nRules, int *result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // The last block can have more threads than packets left
    if (i >= nPackets) return;

    Packet packet = packets[i];
    int match = NO_MATCH;
    for (int j = 0; j < nRules; j++) {
        if (matches(packet, c_rules[j])) {
            match = j;
            break;
        }
    }
    result[i] = match;
}

Times gpuConstant(const Input &in, int *result) {
    Times t = {0, 0, 0, 0};
    if (in.nRules > MAX_CONST_RULES) return t;

    // ---------- Setup (not timed) ----------

    size_t packetBytes = in.nPackets * sizeof(Packet);
    size_t ruleBytes = in.nRules * sizeof(Rule);
    size_t resultBytes = in.nPackets * sizeof(int);

    Packet *d_packets;
    int *d_result;
    CHECK(cudaMalloc((void **)&d_packets, packetBytes));
    CHECK(cudaMalloc((void **)&d_result, resultBytes));
    CHECK(cudaMemcpyToSymbol(c_rules, in.rules, ruleBytes));
    CHECK(cudaDeviceSynchronize());

    // ---------- Timed section ----------

    double t0 = nowMs();
    CHECK(cudaMemcpy(d_packets, in.packets, packetBytes, cudaMemcpyHostToDevice));
    CHECK(cudaDeviceSynchronize());
    double t1 = nowMs();

    // Round up, so the last packets get a block too
    int nBlocks = (in.nPackets + in.blockSize - 1) / in.blockSize;
    constantKernel<<<nBlocks, in.blockSize>>>(d_packets, in.nPackets, in.nRules, d_result);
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
    CHECK(cudaFree(d_result));

    return t;
}