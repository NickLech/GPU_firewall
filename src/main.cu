// Flow: load the data, run and check every version, print a table.
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include "classifier.h"
#include "util.h"

#define REPEAT 5

struct Version {
    const char *name;
    Times (*classify)(const Input &in, int *result);
    int linear;  // index of the same version with linear search, or -1
};

// Each algorithm starts with its two CPU versions: one core, then all cores.
// The very first version is also the reference for the results.
static const Version versions[] = {
    {"cpu-single", cpuSingle, -1},
    {"cpu-parallel", cpuParallel, -1},
    {"gpu-naive", gpuNaive, -1},
    {"gpu-constant", gpuConstant, -1},
    {"gpu-pinned", gpuPinned, -1},
    {"gpu-streams", gpuStreams, -1},
    {"cpu-tss-single", cpuTssSingle, 0},
    {"cpu-tss-parallel", cpuTssParallel, 1},
    {"gpu-tss-naive", gpuTssNaive, 2},
};

#define FIRST_TSS 6  // index of cpu-tss-single

static const int nVersions = sizeof(versions) / sizeof(versions[0]);

static bool faster(const Times &a, const Times &b) { return a.total < b.total; }

// Run a version REPEAT times and return the median.
static Times measure(const Version &v, const Input &in, int *result) {
    Times runs[REPEAT];
    for (int k = 0; k < REPEAT; k++) runs[k] = v.classify(in, result);
    std::sort(runs, runs + REPEAT, faster);
    return runs[REPEAT / 2];
}

static void printTime(double ms) {
    if (ms > 0) printf(" %9.2f", ms);
    else        printf(" %9s", "-");
}

// Speedup over another version, or "-" if there is nothing to compare with.
static void printSpeedup(const Times *other, const Times &t, int width) {
    if (other && other->total > 0) printf(" %*.2fx", width - 1, other->total / t.total);
    else                           printf(" %*s", width, "-");
}

static void printRow(int v, const Times *times, int nPackets, bool ok) {
    const Times &t = times[v];
    printf("%-17s", versions[v].name);
    if (t.total == 0) { printf(" not available for this input\n"); return; }
    printTime(t.copyIn);
    printTime(t.kernel);
    printTime(t.copyOut);
    printTime(t.total);
    printf(" %9.2f", nPackets / t.total / 1e3);

    // Same algorithm, different hardware
    int cpu = v < FIRST_TSS ? 0 : FIRST_TSS;
    printSpeedup(&times[cpu], t, 10);
    printSpeedup(&times[cpu + 1], t, 12);
    // Same hardware, different algorithm
    int linear = versions[v].linear;
    printSpeedup(linear >= 0 ? &times[linear] : NULL, t, 10);

    printf("   %s\n", ok ? "ok" : "WRONG");
}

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

    // 2. Run every version and compare its results with the reference
    Times times[nVersions];
    bool ok[nVersions];
    for (int v = 0; v < nVersions; v++) {
        int *out = v == 0 ? expected : result;
        std::fill(out, out + nPackets, -2);  // clear the previous version's results
        times[v] = measure(versions[v], in, out);
        ok[v] = memcmp(expected, out, nPackets * sizeof(int)) == 0;
    }

    // 3. Report
    int matched = 0;
    for (int i = 0; i < nPackets; i++) matched += expected[i] != NO_MATCH;
    printf("\n%d rules, %d packets (%.1f%% match a rule), %d threads per block\n", nRules, nPackets,
           100.0 * matched / nPackets, blockSize);
    printf("Times in ms, median of %d runs\n\n", REPEAT);
    printf("%-17s %9s %9s %9s %9s %9s %10s %12s %10s   %s\n", "version", "copy in", "kernel",
           "copy out", "total", "Mpkt/s", "vs 1 core", "vs all cores", "vs linear", "check");
    for (int v = 0; v < nVersions; v++)
        printRow(v, times, nPackets, ok[v]);
    printf("\n");

    free(rules);
    free(packets);
    free(expected);
    free(result);
    return 0;
}