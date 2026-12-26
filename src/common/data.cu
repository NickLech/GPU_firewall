// Loads the files written by scripts/prepare_data.py.
#include <algorithm>
#include "classifier.h"
#include "util.h"

static_assert(sizeof(Packet) == 16 && sizeof(Rule) == 28, "layout differs from prepare_data.py");

// Read the first n records of a file.
static void load(const char *path, void *records, size_t recordSize, int n) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s: run scripts/prepare_data.py first\n", path);
        exit(1);
    }
    size_t got = fread(records, recordSize, n, f);
    fclose(f);
    if (got < (size_t)n) {
        fprintf(stderr, "%s has only %zu records, %d requested\n", path, got, n);
        exit(1);
    }
}

// More bits in the masks = more specific.
static bool moreSpecific(const Rule &a, const Rule &b) {
    return __builtin_popcount(a.src_mask) + __builtin_popcount(a.dst_mask) >
           __builtin_popcount(b.src_mask) + __builtin_popcount(b.dst_mask);
}

void loadPackets(Packet *packets, int nPackets) {
    load("data/packets.bin", packets, sizeof(Packet), nPackets);
}

// Specific rules go first, as in a real firewall.
void loadRules(Rule *rules, int nRules) {
    load("data/rules.bin", rules, sizeof(Rule), nRules);
    std::stable_sort(rules, rules + nRules, moreSpecific);
}
