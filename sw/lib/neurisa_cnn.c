// ================================================================================
// NeurISA - CNN inference runtime (implementation)
// ================================================================================

#include "neurisa_cnn.h"
#include "neurisa_intrinsics.h"

// CNN accelerator registers: word index into NEORV32_CFS->REG[] (see rtl/neurisa/neurisa_cfs_cnn.v)
enum {
  CFS_CTRL = 0, CFS_STATUS = 1, CFS_IH = 2, CFS_IW = 3, CFS_IC = 4, CFS_OC = 5, CFS_KS = 6,
  CFS_STRIDE = 7, CFS_PERF_CYC = 8, CFS_PERF_OPS = 9, CFS_WDATA = 10, CFS_FDATA = 11,
  CFS_RESULT = 12, CFS_RADDR = 13, CFS_QUANT = 14, CFS_BDATA = 15
};
#define CFS_REG(i)        (NEORV32_CFS->REG[(i)])
#define CFS_CTRL_START    (1u << 0)
#define CFS_CTRL_RESET    (1u << 1)
#define CFS_STATUS_DONE   (1u << 1)

// ================================================================================
// helpers
// ================================================================================
static inline int32_t sat8(int32_t v) {
  return (v > 127) ? 127 : ((v < -128) ? -128 : v);
}

static inline int8_t activate(int32_t y, int act) {
  if (y < 0) {
    if (act == NEURISA_ACT_RELU)       return 0;
    if (act == NEURISA_ACT_LEAKY_RELU) return (int8_t)(y >> 3);
  }
  return (int8_t)y;
}

static inline int8_t pool4(int8_t a, int8_t b, int8_t c, int8_t d, int avg) {
  if (avg) return (int8_t)(((int32_t)a + b + c + d) >> 2);
  int8_t m = a;
  if (b > m) m = b;
  if (c > m) m = c;
  if (d > m) m = d;
  return m;
}

static inline int stride_of(const neurisa_layer_cfg_t *cfg) {
  return (cfg->stride == 0) ? 1 : cfg->stride;
}

static inline int conv_dim(int n, int s) {  // valid 3x3 convolution output size
  return (n >= 3) ? ((n - 3) / s + 1) : 0;
}

static inline uint32_t pack4(int8_t a, int8_t b, int8_t c, int8_t d) {  // a = lane 0
  return (uint32_t)(uint8_t)a | ((uint32_t)(uint8_t)b << 8) |
         ((uint32_t)(uint8_t)c << 16) | ((uint32_t)(uint8_t)d << 24);
}

// ================================================================================
// setup, timing, geometry
// ================================================================================
void neurisa_init(void) {
  NEURISA_VDOT_RESET(0);
  if (neurisa_cfs_available()) {
    neurisa_cfs_reset();
  }
}

uint32_t neurisa_get_cycles(void) {
  return neorv32_cpu_csr_read(CSR_MCYCLE);
}

int neurisa_out_h(const neurisa_layer_cfg_t *cfg) {
  int h = conv_dim(cfg->input_h, stride_of(cfg));
  return cfg->pool_en ? (h / 2) : h;
}

int neurisa_out_w(const neurisa_layer_cfg_t *cfg) {
  int w = conv_dim(cfg->input_w, stride_of(cfg));
  return cfg->pool_en ? (w / 2) : w;
}

int neurisa_out_size(const neurisa_layer_cfg_t *cfg) {
  return cfg->output_ch * neurisa_out_h(cfg) * neurisa_out_w(cfg);
}

// ================================================================================
// SOFTWARE: plain C
// ================================================================================
// one convolution output; ip = top-left input pixel of channel 0
static int8_t conv_point_sw(const int8_t *ip, const int8_t *wk, int32_t bias, int width,
                            int plane, int in_ch, int shift, int act) {
  int32_t acc = bias;
  for (int ic = 0; ic < in_ch; ic++, ip += plane) {
    const int8_t *p = ip;
    for (int kr = 0; kr < 3; kr++, p += width, wk += 3) {
      acc += wk[0] * p[0] + wk[1] * p[1] + wk[2] * p[2];
    }
  }
  return activate(sat8(acc >> shift), act);
}

static void conv2d_software(const int8_t *in, int8_t *out, const int8_t *w,
                            const int32_t *bias, const neurisa_layer_cfg_t *cfg) {
  const int H = cfg->input_h, W = cfg->input_w, IC = cfg->input_ch, OC = cfg->output_ch;
  const int S = stride_of(cfg), OH = conv_dim(H, S), OW = conv_dim(W, S), plane = H * W;
  const int sh = cfg->shift, act = cfg->act_mode;

  for (int oc = 0; oc < OC; oc++) {
    const int8_t *wk = w + oc * IC * 9;
    if (!cfg->pool_en) {
      for (int r = 0; r < OH; r++) {
        const int8_t *row = in + r * S * W;
        for (int c = 0; c < OW; c++) {
          *out++ = conv_point_sw(row + c * S, wk, bias[oc], W, plane, IC, sh, act);
        }
      }
    } else {
      for (int pr = 0; pr < OH / 2; pr++) {
        const int8_t *row0 = in + (2 * pr) * S * W;
        const int8_t *row1 = row0 + S * W;
        for (int pc = 0; pc < OW / 2; pc++) {
          const int c0 = (2 * pc) * S, c1 = c0 + S;
          int8_t v0 = conv_point_sw(row0 + c0, wk, bias[oc], W, plane, IC, sh, act);
          int8_t v1 = conv_point_sw(row0 + c1, wk, bias[oc], W, plane, IC, sh, act);
          int8_t v2 = conv_point_sw(row1 + c0, wk, bias[oc], W, plane, IC, sh, act);
          int8_t v3 = conv_point_sw(row1 + c1, wk, bias[oc], W, plane, IC, sh, act);
          *out++ = pool4(v0, v1, v2, v3, cfg->pool_mode);
        }
      }
    }
  }
}

// ================================================================================
// ISA_ACCEL: NeurISA custom instructions
// ================================================================================
// kernels pre-packed as 3 words per (oc, ic): taps 0-3, taps 4-7, tap 8
#define NEURISA_MAX_KERNELS 512
static uint32_t kpack[NEURISA_MAX_KERNELS * 3];

static int8_t conv_point_isa(const int8_t *ip, const uint32_t *kp, int32_t bias, int width,
                             int plane, int in_ch, int shift, int act) {
  int32_t acc = bias;
  NEURISA_VDOT_RESET(bias);  // accumulator = bias
  for (int ic = 0; ic < in_ch; ic++, ip += plane, kp += 3) {
    const int8_t *r0 = ip, *r1 = ip + width, *r2 = r1 + width;
    NEURISA_VDOT(pack4(r0[0], r0[1], r0[2], r1[0]), kp[0]);
    NEURISA_VDOT(pack4(r1[1], r1[2], r2[0], r2[1]), kp[1]);
    acc = (int32_t)NEURISA_VDOT((uint32_t)(uint8_t)r2[2], kp[2]);  // accumulated sum
  }
  int32_t y = (int8_t)NEURISA_VQUANT((uint32_t)acc, shift);         // sat8(acc >> shift)
  if (act == NEURISA_ACT_RELU) {
    return (int8_t)NEURISA_VRELU((uint32_t)(uint8_t)y);
  }
  return activate(y, act);
}

static void conv2d_isa(const int8_t *in, int8_t *out, const int8_t *w,
                       const int32_t *bias, const neurisa_layer_cfg_t *cfg) {
  const int H = cfg->input_h, W = cfg->input_w, IC = cfg->input_ch, OC = cfg->output_ch;
  const int S = stride_of(cfg), OH = conv_dim(H, S), OW = conv_dim(W, S), plane = H * W;
  const int sh = cfg->shift, act = cfg->act_mode;
  const int nk = OC * IC;

  if (nk > NEURISA_MAX_KERNELS) {  // does not fit the packing buffer
    conv2d_software(in, out, w, bias, cfg);
    return;
  }
  for (int k = 0; k < nk; k++) {
    const int8_t *t = w + 9 * k;
    kpack[3 * k + 0] = pack4(t[0], t[1], t[2], t[3]);
    kpack[3 * k + 1] = pack4(t[4], t[5], t[6], t[7]);
    kpack[3 * k + 2] = (uint32_t)(uint8_t)t[8];
  }

  for (int oc = 0; oc < OC; oc++) {
    const uint32_t *kp = kpack + 3 * oc * IC;
    if (!cfg->pool_en) {
      for (int r = 0; r < OH; r++) {
        const int8_t *row = in + r * S * W;
        for (int c = 0; c < OW; c++) {
          *out++ = conv_point_isa(row + c * S, kp, bias[oc], W, plane, IC, sh, act);
        }
      }
    } else {
      for (int pr = 0; pr < OH / 2; pr++) {
        const int8_t *row0 = in + (2 * pr) * S * W;
        const int8_t *row1 = row0 + S * W;
        for (int pc = 0; pc < OW / 2; pc++) {
          const int c0 = (2 * pc) * S, c1 = c0 + S;
          int8_t v0 = conv_point_isa(row0 + c0, kp, bias[oc], W, plane, IC, sh, act);
          int8_t v1 = conv_point_isa(row0 + c1, kp, bias[oc], W, plane, IC, sh, act);
          int8_t v2 = conv_point_isa(row1 + c0, kp, bias[oc], W, plane, IC, sh, act);
          int8_t v3 = conv_point_isa(row1 + c1, kp, bias[oc], W, plane, IC, sh, act);
          if (cfg->pool_mode) {
            *out++ = pool4(v0, v1, v2, v3, 1);
          } else {
            *out++ = (int8_t)NEURISA_VPOOL(pack4(v0, v1, v2, v3));  // max of 4 lanes
          }
        }
      }
    }
  }
}

// ================================================================================
// CFS_ACCEL: NeurISA CNN accelerator
// ================================================================================
int neurisa_cfs_available(void) {
  if (neorv32_cfs_available() == 0) {
    return 0;
  }
  return (CFS_REG(CFS_KS) == 3) ? 1 : 0;  // NeurISA accelerator: kernel size register
}

void neurisa_cfs_reset(void) {
  CFS_REG(CFS_CTRL) = CFS_CTRL_RESET;  // engine reset, buffer pointers to 0
  CFS_REG(CFS_CTRL) = 0;
}

static void cfs_write_bytes(int reg, const int8_t *p, int n) {
  if ((((uint32_t)p) & 3) == 0) {
    const uint32_t *w = (const uint32_t *)p;
    int nw = n >> 2;
    for (int i = 0; i < nw; i++) {
      CFS_REG(reg) = w[i];
    }
    p += 4 * nw;
    n -= 4 * nw;
  }
  while (n > 0) {  // unaligned data or the tail
    uint32_t t = 0;
    for (int i = 0; (i < 4) && (i < n); i++) {
      t |= (uint32_t)(uint8_t)p[i] << (8 * i);
    }
    CFS_REG(reg) = t;
    p += 4;
    n -= 4;
  }
}

void neurisa_cfs_load_weights(const int8_t *w, int n) {
  cfs_write_bytes(CFS_WDATA, w, n);
}

void neurisa_cfs_load_features(const int8_t *x, int n) {
  cfs_write_bytes(CFS_FDATA, x, n);
}

void neurisa_cfs_load_bias(const int32_t *b, int n) {
  for (int i = 0; i < n; i++) {
    CFS_REG(CFS_BDATA) = (uint32_t)b[i];
  }
}

static uint32_t cfs_ctrl_bits(const neurisa_layer_cfg_t *cfg) {
  return ((uint32_t)(cfg->act_mode & 3) << 2) | ((uint32_t)(cfg->pool_en & 1) << 4) |
         ((uint32_t)(cfg->pool_mode & 1) << 5);
}

void neurisa_cfs_configure(const neurisa_layer_cfg_t *cfg) {
  CFS_REG(CFS_IH)     = cfg->input_h;
  CFS_REG(CFS_IW)     = cfg->input_w;
  CFS_REG(CFS_IC)     = cfg->input_ch;
  CFS_REG(CFS_OC)     = cfg->output_ch;
  CFS_REG(CFS_STRIDE) = stride_of(cfg);
  CFS_REG(CFS_QUANT)  = cfg->shift;
  CFS_REG(CFS_CTRL)   = cfs_ctrl_bits(cfg);
}

void neurisa_cfs_start(void) {
  CFS_REG(CFS_CTRL) = CFS_REG(CFS_CTRL) | CFS_CTRL_START;
}

void neurisa_cfs_wait_done(void) {
  while ((CFS_REG(CFS_STATUS) & CFS_STATUS_DONE) == 0) {
    asm volatile ("nop");
  }
}

void neurisa_cfs_read_output(int8_t *out, int n) {
  CFS_REG(CFS_RADDR) = 0;
  if ((((uint32_t)out) & 3) == 0) {
    uint32_t *o = (uint32_t *)out;
    int nw = n >> 2;
    for (int i = 0; i < nw; i++) {
      o[i] = CFS_REG(CFS_RESULT);
    }
    out += 4 * nw;
    n -= 4 * nw;
  }
  while (n > 0) {
    uint32_t t = CFS_REG(CFS_RESULT);
    for (int i = 0; (i < 4) && (i < n); i++) {
      out[i] = (int8_t)(t >> (8 * i));
    }
    out += 4;
    n -= 4;
  }
}

uint32_t neurisa_cfs_cycles(void) {
  return CFS_REG(CFS_PERF_CYC);
}

uint32_t neurisa_cfs_ops(void) {
  return CFS_REG(CFS_PERF_OPS);
}

static void conv2d_cfs(const int8_t *in, int8_t *out, const int8_t *w,
                       const int32_t *bias, const neurisa_layer_cfg_t *cfg) {
  neurisa_cfs_reset();
  neurisa_cfs_load_weights(w, cfg->output_ch * cfg->input_ch * 9);
  neurisa_cfs_load_bias(bias, cfg->output_ch);
  neurisa_cfs_load_features(in, cfg->input_ch * cfg->input_h * cfg->input_w);
  neurisa_cfs_configure(cfg);
  neurisa_cfs_start();
  neurisa_cfs_wait_done();
  neurisa_cfs_read_output(out, neurisa_out_size(cfg));
}

// ================================================================================
// layer dispatch
// ================================================================================
void neurisa_conv2d(const int8_t *input, int8_t *output, const int8_t *weights,
                    const int32_t *bias, const neurisa_layer_cfg_t *cfg,
                    neurisa_exec_mode_t mode) {
  switch (mode) {
    case NEURISA_MODE_ISA_ACCEL: conv2d_isa(input, output, weights, bias, cfg); break;
    case NEURISA_MODE_CFS_ACCEL: conv2d_cfs(input, output, weights, bias, cfg); break;
    default:                     conv2d_software(input, output, weights, bias, cfg); break;
  }
}

void neurisa_dense(const int8_t *input, int32_t *output, const int8_t *weights,
                   const int32_t *bias, int input_size, int output_size,
                   neurisa_exec_mode_t mode) {
  const int aligned = ((((uint32_t)input) | ((uint32_t)weights) | (uint32_t)input_size) & 3) == 0;

  for (int o = 0; o < output_size; o++) {
    const int8_t *wr = weights + o * input_size;
    int32_t acc = bias[o];
    if ((mode != NEURISA_MODE_SOFTWARE) && aligned) {
      const uint32_t *x  = (const uint32_t *)input;
      const uint32_t *ww = (const uint32_t *)wr;
      NEURISA_VDOT_RESET(acc);
      for (int i = 0; i < (input_size >> 2); i++) {
        acc = (int32_t)NEURISA_VDOT(x[i], ww[i]);  // 4 MACs per instruction
      }
    } else {
      for (int i = 0; i < input_size; i++) {
        acc += input[i] * wr[i];
      }
    }
    output[o] = acc;
  }
}

void neurisa_relu(int8_t *data, int size, neurisa_exec_mode_t mode) {
  int i = 0;
  if ((mode != NEURISA_MODE_SOFTWARE) && ((((uint32_t)data) & 3) == 0)) {
    uint32_t *packed = (uint32_t *)data;
    for (; i + 4 <= size; i += 4) {
      packed[i >> 2] = NEURISA_VRELU(packed[i >> 2]);
    }
  }
  for (; i < size; i++) {
    if (data[i] < 0) {
      data[i] = 0;
    }
  }
}

int neurisa_argmax(const int32_t *values, int n) {
  int best = 0;
  for (int i = 1; i < n; i++) {
    if (values[i] > values[best]) {
      best = i;
    }
  }
  return best;
}
