// Builds the hash table on the CPU, once, before the packets arrive.
#include <stdlib.h>
#include "tuple.h"

bool buildTuples(const Rule *rules, int nRules, TupleTable &table) {
    // Empty table. nSlots is a power of two, so "& (nSlots - 1)" works as a modulo
    table.nTuples = 0;
    table.nSlots = 1;
    while (table.nSlots < (uint32_t)SLOTS_PER_RULE * nRules) table.nSlots *= 2;
    table.slots = (int *)malloc(table.nSlots * sizeof(int));
    for (uint32_t s = 0; s < table.nSlots; s++) table.slots[s] = NO_MATCH;

    for (int j = 0; j < nRules; j++) {
        const Rule &r = rules[j];
        uint16_t port_mask = (r.dst_port_lo == r.dst_port_hi) ? 0xFFFF : 0;

        // Look for this combination of masks among the known tuples
        int k = 0;
        while (k < table.nTuples && (table.tuples[k].src_mask != r.src_mask ||
                                     table.tuples[k].dst_mask != r.dst_mask ||
                                     table.tuples[k].port_mask != port_mask)) {
            k++;
        }

        // Not found: add it
        if (k == table.nTuples) {
            if (k == MAX_TUPLES) {
                free(table.slots);
                return false;
            }
            table.tuples[k].src_mask = r.src_mask;
            table.tuples[k].dst_mask = r.dst_mask;
            table.tuples[k].port_mask = port_mask;
            table.nTuples++;
        }

        // Store the rule in its slot, or in the first free one after it
        uint32_t slot = hashKey(r.src_ip, r.dst_ip, r.dst_port_lo & port_mask) & (table.nSlots - 1);
        while (table.slots[slot] != NO_MATCH) slot = (slot + 1) & (table.nSlots - 1);
        table.slots[slot] = j;
    }
    return true;
}