// ================================================================================
// NeurISA - CNN inference runtime (header)
// ================================================================================
// INT8 CNN layers in three interchangeable implementations that give bit-identical
// results:
//   NEURISA_MODE_SOFTWARE   plain C on the RV32 core (the software-only baseline)
//   NEURISA_MODE_ISA_ACCEL  NeurISA custom instructions (VDOT, VQUANT, VRELU, VPOOL)
//   NEURISA_MODE_CFS_ACCEL  NeurISA CNN accelerator in NEORV32's CFS (convolutions);
//                           dense layers use the custom instructions
//
// Convolution layer arithmetic (what the accelerator implements):
//   acc = bias[oc] + sum over ic, kr, kc of w[oc][ic][kr][kc] * x[ic][r*S + kr][c*S + kc]
//   y   = act(sat8(acc >> shift))        act: ReLU, leaky ReLU (y >> 3 if y < 0) or none
//   optional 2x2 pooling (max, or average rounded toward minus infinity)
// 3x3 kernels, valid convolution, stride 1..3. Layouts: x [ic][h][w],
// w [oc][ic][3][3], output [oc][h][w]. Buffers passed to the ISA and CFS paths
// should be 4-byte aligned.
// ================================================================================

#ifndef NEURISA_CNN_H
#define NEURISA_CNN_H

#include <stdint.h>
#include <neorv32.h>

typedef enum {
  NEURISA_MODE_SOFTWARE  = 0,
  NEURISA_MODE_ISA_ACCEL = 1,
  NEURISA_MODE_CFS_ACCEL = 2
} neurisa_exec_mode_t;

typedef enum {
  NEURISA_ACT_RELU       = 0,
  NEURISA_ACT_LEAKY_RELU = 1,
  NEURISA_ACT_NONE       = 2
} neurisa_act_t;

typedef struct {
  uint8_t input_h;
  uint8_t input_w;
  uint8_t input_ch;
  uint8_t output_ch;
  uint8_t stride;     // 1..3 (0 is treated as 1)
  uint8_t act_mode;   // neurisa_act_t
  uint8_t pool_en;    // 1 = 2x2 pooling after the activation
  uint8_t pool_mode;  // 0 = max, 1 = average
  uint8_t shift;      // requantisation shift
} neurisa_layer_cfg_t;

// --- setup and timing -----------------------------------------------------------
void     neurisa_init(void);
uint32_t neurisa_get_cycles(void);

// --- layer geometry ---------------------------------------------------------------
int neurisa_out_h(const neurisa_layer_cfg_t *cfg);     // output rows (after pooling)
int neurisa_out_w(const neurisa_layer_cfg_t *cfg);     // output columns (after pooling)
int neurisa_out_size(const neurisa_layer_cfg_t *cfg);  // output bytes, all channels

// --- layers -------------------------------------------------------------------------
// 3x3 convolution + bias + requantisation + activation (+ 2x2 pooling)
void neurisa_conv2d(const int8_t *input, int8_t *output,
                    const int8_t *weights, const int32_t *bias,
                    const neurisa_layer_cfg_t *cfg, neurisa_exec_mode_t mode);

// fully connected: output[o] = bias[o] + sum_i input[i] * weights[o][i] (INT32)
void neurisa_dense(const int8_t *input, int32_t *output,
                   const int8_t *weights, const int32_t *bias,
                   int input_size, int output_size, neurisa_exec_mode_t mode);

// in-place ReLU on INT8 data (VRELU in the accelerated modes)
void neurisa_relu(int8_t *data, int size, neurisa_exec_mode_t mode);

int neurisa_argmax(const int32_t *values, int n);

// --- CNN accelerator (CFS) ------------------------------------------------------------
int      neurisa_cfs_available(void);    // 1 if the NeurISA CNN accelerator responds
void     neurisa_cfs_reset(void);        // reset the engine and the buffer pointers
void     neurisa_cfs_load_weights(const int8_t *w, int n);
void     neurisa_cfs_load_features(const int8_t *x, int n);
void     neurisa_cfs_load_bias(const int32_t *b, int n);
void     neurisa_cfs_configure(const neurisa_layer_cfg_t *cfg);
void     neurisa_cfs_start(void);
void     neurisa_cfs_wait_done(void);
void     neurisa_cfs_read_output(int8_t *out, int n);
uint32_t neurisa_cfs_cycles(void);       // accelerator cycles of the last layer
uint32_t neurisa_cfs_ops(void);          // operations of the last layer (2 per MAC)

#endif // NEURISA_CNN_H
