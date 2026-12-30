// CPU, all cores, tuple space search
#include <stdlib.h>
#include "../tuple.h"
#include "util.h"

Times cpuTssParallel(const Input &in, int *result) {
    Times t = {0, 0, 0, 0};

    // Setup, not timed: put the rules in the hash table
    TupleTable table;
    if (!buildTuples(in.rules, in.nRules, table)) return t;

    // Timed: same loop as single.cu, but the cores share the packets, 1024 at a time
    double start = nowMs();
    #pragma omp parallel for schedule(dynamic, 1024)
    for (int i = 0; i < in.nPackets; i++) {
        result[i] = tupleSearch(in.packets[i], in.rules, table.tuples, table.nTuples,
                                table.slots, table.nSlots);
    }
    t.total = nowMs() - start;

    free(table.slots);
    return t;
}