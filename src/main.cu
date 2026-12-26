// Flow: load the data, run and check every version, print CSV.
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include "classifier.h"
#include "util.h"

#define REPEAT 5

struct Version {
    const char *name;
    Times (*classify)(const Input &in, int *result);
};

static const Version versions[] = {
    {"cpu-linear", cpuLinear},  // reference, keep first
    {"cpu-parallel", cpuParallel},
    {"gpu-naive", gpuNaive},
};

static bool faster(const Times &a, const Times &b) { return a.total < b.total; }

int main(int argc, char **argv) {
    int nRules    = argc > 1 ? atoi(argv[1]) : 1024;
    int nPackets  = argc > 2 ? atoi(argv[2]) : 1 << 20;
    int blockSize = argc > 3 ? atoi(argv[3]) : 256;
    if (nRules < 1 || nPackets < 1 || blockSize < 1) {
        fprintf(stderr, "usage: %s [rules] [packets] [threads per block]\n", argv[0]);
        return 1;
    }

    // 1. Input data
    Rule *rules     = (Rule *)malloc(nRules * sizeof(Rule));
    Packet *packets = (Packet *)malloc(nPackets * sizeof(Packet));
    int *expected   = (int *)malloc(nPackets * sizeof(int));
    int *result     = (int *)malloc(nPackets * sizeof(int));
    loadRules(rules, nRules);
    loadPackets(packets, nPackets);
    Input in = {packets, nPackets, rules, nRules, blockSize};

    printf("version,rules,packets,block,copy_in_ms,kernel_ms,copy_out_ms,total_ms,mpps,check\n");
    for (const Version &v : versions) {
        // 2. Run, keep the median time
        Times runs[REPEAT];
        for (int k = 0; k < REPEAT; k++) runs[k] = v.classify(in, result);
        std::sort(runs, runs + REPEAT, faster);
        Times t = runs[REPEAT / 2];
        if (t.total == 0) {
            fprintf(stderr, "%s: not implemented\n", v.name);
            continue;
        }

        // 3. Check against the reference
        if (&v == versions) memcpy(expected, result, nPackets * sizeof(int));
        bool ok = memcmp(expected, result, nPackets * sizeof(int)) == 0;

        // 4. Report
        printf("%s,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.2f,%s\n", v.name, nRules, nPackets, blockSize,
               t.copyIn, t.kernel, t.copyOut, t.total, nPackets / t.total / 1e3, ok ? "ok" : "WRONG");
    }

    free(rules);
    free(packets);
    free(expected);
    free(result);
    return 0;
}
