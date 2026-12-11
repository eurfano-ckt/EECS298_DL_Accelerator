// Dataflow ResNet-8: number types. v1 is float everywhere so it can be checked against the same golden
// vectors (and compared with the same precision) as the team's v0 shared-engine baseline.
// A fixed-point variant changes only these typedefs (plus pragmas tuned for the new latencies).
#pragma once

typedef float data_t;  // activations on the streams
typedef float wt_t;    // weights and biases
typedef float acc_t;   // accumulators
