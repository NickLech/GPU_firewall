// CPU, all cores. This is the baseline the GPU has to beat.
//
// TODO 1
// [ ] Copy the loop from linear.cu
// [ ] Run the packet loop in parallel: #pragma omp parallel for
// [ ] Compare schedule(static) and schedule(dynamic, 1024)
#include "classifier.h"
#include "util.h"

Times cpuParallel(const Input &in, int *result) {
    Times t = {0, 0, 0, 0};
    return t;
}
