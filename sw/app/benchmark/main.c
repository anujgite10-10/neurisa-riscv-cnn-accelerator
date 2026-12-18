// ================================================================================
// NeurISA - 3x3 convolution layer benchmark
// ================================================================================
// One 8x8x1 -> 6x6x1 convolution layer (ReLU, requantisation shift 8) in the three
// execution modes of the runtime library, timed with mcycle and checked against
// the software result.
// ================================================================================

#include <neorv32.h>
#include "neurisa_cnn.h"

static int8_t input[8 * 8] __attribute__((aligned(4)));
static int8_t output[3][6 * 6] __attribute__((aligned(4)));
static const int8_t weights[9] __attribute__((aligned(4))) = {-4, -3, -2, -1, 0, 1, 2, 3, 4};
static const int32_t bias[1] = {0};

static const char *names[3] = {"SOFTWARE ", "ISA_ACCEL", "CFS_ACCEL"};

int main(void) {
  neorv32_uart0_setup(19200, 0);
  neurisa_init();

  for (int i = 0; i < 64; i++) {
    input[i] = (int8_t)(i & 0x7F);
  }
  const neurisa_layer_cfg_t cfg = {
    .input_h = 8, .input_w = 8, .input_ch = 1, .output_ch = 1, .stride = 1,
    .act_mode = NEURISA_ACT_RELU, .pool_en = 0, .pool_mode = 0, .shift = 8
  };

  neorv32_uart0_printf("\nNeurISA layer benchmark: 8x8x1 conv3x3 -> 6x6x1\n");
  int modes = neurisa_cfs_available() ? 3 : 2;
  uint32_t cycles[3] = {0};

  for (int m = 0; m < modes; m++) {
    uint32_t t0 = neurisa_get_cycles();
    neurisa_conv2d(input, output[m], weights, bias, &cfg, (neurisa_exec_mode_t)m);
    cycles[m] = neurisa_get_cycles() - t0;
    int same = 1;
    for (int i = 0; i < 36; i++) {
      if (output[m][i] != output[0][i]) same = 0;
    }
    uint32_t x100 = (cycles[0] * 100u + cycles[m] / 2u) / cycles[m];
    neorv32_uart0_printf("  %s %u cycles  speedup %u.%u%ux  %s\n", names[m], cycles[m],
                         x100 / 100u, (x100 / 10u) % 10u, x100 % 10u,
                         same ? "output matches SOFTWARE" : "OUTPUT MISMATCH");
  }
  neorv32_uart0_printf("[DONE]\n");
  return 0;
}
