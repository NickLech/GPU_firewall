// Tuple space search: rules with the same masks form a tuple, found by hashing.
#pragma once
#include "classifier.h"

#define MAX_TUPLES 64
#define SLOTS_PER_RULE 8  // mostly empty table: lookups stop early

struct Tuple {
    uint32_t src_mask, dst_mask;
    uint16_t port_mask;  // 0xFFFF = exact destination port, 0 = ignored
};

struct TupleTable {
    Tuple tuples[MAX_TUPLES];
    int nTuples;
    int *slots;       // rule index, or NO_MATCH if empty
    uint32_t nSlots;  // power of two
};

// Mix the masked fields into one number.
__host__ __device__ inline uint32_t hashKey(uint32_t src, uint32_t dst, uint16_t port) {
    uint32_t h = src * 0x9E3779B1u;
    h = (h ^ (h >> 15) ^ dst) * 0x85EBCA77u;
    h = (h ^ (h >> 13) ^ port) * 0xC2B2AE3Du;
    return h ^ (h >> 16);
}

// Same result as linear search: the lowest matching index, or NO_MATCH.
__host__ __device__ inline int tupleSearch(const Packet &p, const Rule *rules, const Tuple *tuples,
                                           int nTuples, const int *slots, uint32_t nSlots) {
    int match = NO_MATCH;
    for (int k = 0; k < nTuples; k++) {
        // Where a rule of this tuple matching the packet would be stored
        uint32_t slot = hashKey(p.src_ip & tuples[k].src_mask,
                                p.dst_ip & tuples[k].dst_mask,
                                p.dst_port & tuples[k].port_mask) & (nSlots - 1);

        // Check every rule up to the first empty slot, keep the one with highest priority
        while (slots[slot] != NO_MATCH) {
            int j = slots[slot];
            if ((match == NO_MATCH || j < match) && matches(p, rules[j])) match = j;
            slot = (slot + 1) & (nSlots - 1);
        }
    }
    return match;
}

// Returns false if there are more than MAX_TUPLES tuples. Free table.slots after use.
bool buildTuples(const Rule *rules, int nRules, TupleTable &table);

// Defined in tss/gpu/naive.cu, also used by pinned.cu
__global__ void tssNaiveKernel(const Packet *packets, int nPackets, const Rule *rules,
                               const Tuple *tuples, int nTuples,
                               const int *slots, uint32_t nSlots, int *result);