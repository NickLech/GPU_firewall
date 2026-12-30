// CPU, one core, tuple space search
#include <stdlib.h>
#include "../tuple.h"
#include "util.h"

Times cpuTssSingle(const Input &in, int *result) {
    Times t = {0, 0, 0, 0};

    // Setup, not timed: put the rules in the hash table
    TupleTable table;
    if (!buildTuples(in.rules, in.nRules, table)) return t;

    // Timed: look up each packet in the table, one after the other
    double start = nowMs();
    for (int i = 0; i < in.nPackets; i++) {
        result[i] = tupleSearch(in.packets[i], in.rules, table.tuples, table.nTuples,
                                table.slots, table.nSlots);
    }
    t.total = nowMs() - start;

    free(table.slots);
    return t;
}