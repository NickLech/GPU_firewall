// Flow: load the data, run and check every version, print a table per algorithm.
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
    {"gpu-tss-constant", gpuTssConstant, 3},
    {"gpu-tss-pinned", gpuTssPinned, 4},
    {"gpu-tss-streams", gpuTssStreams, 5},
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

// Speedup over another version, or "-" if that one has no time.
static void printSpeedup(const Times &other, const Times &t, int width) {
    if (other.total > 0) printf(" %*.2fx", width - 1, other.total / t.total);
    else                 printf(" %*s", width, "-");
}

// Print the versions from first to last - 1, which all use the same algorithm.
// The first two are its CPU versions: the speedups in the table refer to them.
static void printTable(const char *title, int first, int last, const Times *times,
                       const bool *ok, int nPackets) {
    const char *single = versions[first].name, *parallel = versions[first + 1].name;
    int w1 = strlen(single) + 4, w2 = strlen(parallel) + 4;
    bool hasLinear = versions[first].linear >= 0;

    printf("%s\n", title);
    printf("%-17s %9s %9s %9s %9s %9s  vs %s  vs %s", "version", "copy in", "kernel", "copy out",
           "total", "Mpkt/s", single, parallel);
    if (hasLinear) printf("  %-22s", "vs linear search");
    printf("  check\n");

    for (int v = first; v < last; v++) {
        const Times &t = times[v];
        printf("%-17s", versions[v].name);
        if (t.total == 0) { printf(" not available for this input\n"); continue; }
        printTime(t.copyIn);
        printTime(t.kernel);
        printTime(t.copyOut);
        printTime(t.total);
        printf(" %9.2f", nPackets / t.total / 1e3);
        printSpeedup(times[first], t, w1);
        printSpeedup(times[first + 1], t, w2);
        if (hasLinear) {
            int linear = versions[v].linear;
            printSpeedup(times[linear], t, 8);
            printf(" %-14s", versions[linear].name);
        }
        printf("  %s\n", ok[v] ? "ok" : "WRONG");
    }
    printf("\n");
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
    printTable("LINEAR SEARCH", 0, FIRST_TSS, times, ok, nPackets);
    printTable("TUPLE SPACE SEARCH", FIRST_TSS, nVersions, times, ok, nPackets);

    free(rules);
    free(packets);
    free(expected);
    free(result);
    return 0;
}