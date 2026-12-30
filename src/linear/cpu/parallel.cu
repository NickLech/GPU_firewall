// CPU, all cores. This is the baseline the GPU has to beat.
// To choose the number of threads: OMP_NUM_THREADS=8 ./classifier
#include "classifier.h"
#include "util.h"

Times cpuParallel(const Input &in, int *result) {
    double start = nowMs();
    // Packets are independent and each thread writes different elements of result so no locks are needed.
    // The search stops at the first match, so packets need different amounts of work:
    // with "dynamic" a thread takes a new group of 1024 packets when it finishes one.
    #pragma omp parallel for schedule(dynamic, 1024)
    for (int i = 0; i < in.nPackets; i++) {
        result[i] = NO_MATCH;
        for (int j = 0; j < in.nRules; j++) {
            if (matches(in.packets[i], in.rules[j])) { result[i] = j; break; }
        }
    }
    Times t = {0, 0, 0, nowMs() - start};
    return t;
}
