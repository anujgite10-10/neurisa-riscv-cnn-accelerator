// =============================================================================
// NeurISA - 3x3 convolution layer for Vitis HLS
// =============================================================================
// Same arithmetic as the RTL accelerator (rtl/neurisa/neurisa_cfs_cnn.v), for
// the layer type the MNIST network uses: stride 1, valid convolution,
//   y = relu?(sat8((bias + sum w * x) >> shift)), optional 2x2 max-pooling.
// Layouts: in [ic][ih][iw], weights [oc][ic][3][3], out [oc][h][w] (INT8).
// =============================================================================
#ifndef CNN_CONV3X3_H
#define CNN_CONV3X3_H

#include <stdint.h>

#define CNN_MAX_H  32
#define CNN_MAX_W  32
#define CNN_MAX_IC 16
#define CNN_MAX_OC 16

void cnn_conv3x3(const int8_t *in, const int8_t *weights, const int32_t *bias, int8_t *out,
                 int ih, int iw, int ic, int oc, int shift, int relu, int pool);

#endif
