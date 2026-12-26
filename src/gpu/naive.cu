// GPU, first version: one thread per packet, everything in global memory.
//
// TODO 2
// Kernel (naiveKernel)
// [ ] Compute the packet index from blockIdx, blockDim, threadIdx
// [ ] Return if the index is past the last packet
// [ ] Loop over the rules, store the first match or NO_MATCH
// Host (gpuNaive)
// [ ] Allocate packets, rules and result on the device
// [ ] Copy the rules (setup, not timed)
// [ ] Copy the packets in               -> t.copyIn
// [ ] Launch the kernel and wait        -> t.kernel
// [ ] Copy the results out              -> t.copyOut, t.total
// [ ] Free the device memory
// [ ] Wrap every CUDA call in CHECK()
#include "classifier.h"
#include "util.h"

Times gpuNaive(const Input &in, int *result) {
    Times t = {0, 0, 0, 0};
    return t;
}
