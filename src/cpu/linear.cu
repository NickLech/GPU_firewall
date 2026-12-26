// CPU, one core. Reference: every other version must give the same results.
#include "classifier.h"
#include "util.h"

Times cpuLinear(const Input &in, int *result) {
    double start = nowMs();
    for (int i = 0; i < in.nPackets; i++) {
        result[i] = NO_MATCH;
        for (int j = 0; j < in.nRules; j++) {
            if (matches(in.packets[i], in.rules[j])) { result[i] = j; break; }
        }
    }
    Times t = {0, 0, 0, nowMs() - start};
    return t;
}
