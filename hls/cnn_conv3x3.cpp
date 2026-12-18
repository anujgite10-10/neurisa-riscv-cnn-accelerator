// =============================================================================
// NeurISA - 3x3 convolution layer for Vitis HLS
// =============================================================================
// AXI4 master ports for the tensors, AXI4-Lite for the layer parameters and
// control, so the exported IP can sit on an AXI interconnect in a Vivado block
// design. The kernel copies the input feature map and the weights into local
// memories, then computes nine MACs per cycle: the feature map is partitioned
// 3 x 3 so one 3x3 window is read in a single cycle.
// =============================================================================
#include "cnn_conv3x3.h"

static int8_t sat8(int32_t v) {
#pragma HLS INLINE
  return (int8_t)((v > 127) ? 127 : ((v < -128) ? -128 : v));
}

void cnn_conv3x3(const int8_t *in, const int8_t *weights, const int32_t *bias, int8_t *out,
                 int ih, int iw, int ic, int oc, int shift, int relu, int pool) {
#pragma HLS INTERFACE mode=m_axi port=in      offset=slave bundle=gmem0 depth=16384
#pragma HLS INTERFACE mode=m_axi port=weights offset=slave bundle=gmem1 depth=2304
#pragma HLS INTERFACE mode=m_axi port=bias    offset=slave bundle=gmem1 depth=16
#pragma HLS INTERFACE mode=m_axi port=out     offset=slave bundle=gmem0 depth=14400
#pragma HLS INTERFACE mode=s_axilite port=in
#pragma HLS INTERFACE mode=s_axilite port=weights
#pragma HLS INTERFACE mode=s_axilite port=bias
#pragma HLS INTERFACE mode=s_axilite port=out
#pragma HLS INTERFACE mode=s_axilite port=ih
#pragma HLS INTERFACE mode=s_axilite port=iw
#pragma HLS INTERFACE mode=s_axilite port=ic
#pragma HLS INTERFACE mode=s_axilite port=oc
#pragma HLS INTERFACE mode=s_axilite port=shift
#pragma HLS INTERFACE mode=s_axilite port=relu
#pragma HLS INTERFACE mode=s_axilite port=pool
#pragma HLS INTERFACE mode=s_axilite port=return

  int8_t fmap[CNN_MAX_IC][CNN_MAX_H][CNN_MAX_W];
#pragma HLS ARRAY_PARTITION variable=fmap type=cyclic factor=3 dim=2
#pragma HLS ARRAY_PARTITION variable=fmap type=cyclic factor=3 dim=3
  int8_t wbuf[CNN_MAX_OC][CNN_MAX_IC][9];
#pragma HLS ARRAY_PARTITION variable=wbuf type=complete dim=3
  int32_t bbuf[CNN_MAX_OC];

load_fmap:
  for (int c = 0; c < ic; c++) {
    for (int y = 0; y < ih; y++) {
      for (int x = 0; x < iw; x++) {
#pragma HLS PIPELINE II=1
        fmap[c][y][x] = in[(c * ih + y) * iw + x];
      }
    }
  }

load_weights:
  for (int f = 0; f < oc; f++) {
    for (int c = 0; c < ic; c++) {
      for (int k = 0; k < 9; k++) {
#pragma HLS PIPELINE II=1
        wbuf[f][c][k] = weights[(f * ic + c) * 9 + k];
      }
    }
  }

load_bias:
  for (int f = 0; f < oc; f++) {
#pragma HLS PIPELINE II=1
    bbuf[f] = bias[f];
  }

  const int oh = ih - 2, ow = iw - 2;
  const int ph = pool ? oh / 2 : oh;
  const int pw = pool ? ow / 2 : ow;
  const int win = pool ? 4 : 1;
  int o = 0;

compute:
  for (int f = 0; f < oc; f++) {
    for (int py = 0; py < ph; py++) {
      for (int px = 0; px < pw; px++) {
        int8_t best = -128;
      window:
        for (int s = 0; s < win; s++) {
          const int y = pool ? 2 * py + (s >> 1) : py;
          const int x = pool ? 2 * px + (s & 1) : px;
          int32_t acc = bbuf[f];
        channels:
          for (int c = 0; c < ic; c++) {
#pragma HLS PIPELINE II=1
            for (int k = 0; k < 9; k++) {
#pragma HLS UNROLL
              acc += wbuf[f][c][k] * fmap[c][y + k / 3][x + k % 3];
            }
          }
          int8_t v = sat8(acc >> shift);
          if (relu && v < 0) v = 0;
          if (v > best) best = v;  // 2x2 max-pool, or the single value
        }
        out[o++] = best;
      }
    }
  }
}
