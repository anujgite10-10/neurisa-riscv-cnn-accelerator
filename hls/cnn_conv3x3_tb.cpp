// =============================================================================
// NeurISA - C testbench for the Vitis HLS convolution kernel
// =============================================================================
// 1. 300 random layers against a plain reference implementation.
// 2. The trained MNIST network (sw/app/mnist_demo/mnist_model.h): both
//    convolutions run through the kernel, the dense layer in C; the logits must
//    equal the integer model's logits for all embedded digits.
// Returns 0 when everything matches (Vitis HLS C-simulation convention).
// =============================================================================
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "cnn_conv3x3.h"
#include "mnist_model.h"

static int8_t sat8_ref(int32_t v) { return (int8_t)((v > 127) ? 127 : ((v < -128) ? -128 : v)); }

static void ref_layer(const int8_t *in, const int8_t *w, const int32_t *b, int8_t *out,
                      int ih, int iw, int ic, int oc, int shift, int relu, int pool) {
  const int oh = ih - 2, ow = iw - 2;
  static int8_t conv[CNN_MAX_OC * CNN_MAX_H * CNN_MAX_W];
  for (int f = 0; f < oc; f++)
    for (int y = 0; y < oh; y++)
      for (int x = 0; x < ow; x++) {
        int32_t acc = b[f];
        for (int c = 0; c < ic; c++)
          for (int ky = 0; ky < 3; ky++)
            for (int kx = 0; kx < 3; kx++)
              acc += w[((f * ic + c) * 3 + ky) * 3 + kx] * in[(c * ih + y + ky) * iw + x + kx];
        int8_t v = sat8_ref(acc >> shift);
        if (relu && v < 0) v = 0;
        conv[(f * oh + y) * ow + x] = v;
      }
  if (!pool) {
    for (int i = 0; i < oc * oh * ow; i++) out[i] = conv[i];
    return;
  }
  const int ph = oh / 2, pw = ow / 2;
  for (int f = 0; f < oc; f++)
    for (int y = 0; y < ph; y++)
      for (int x = 0; x < pw; x++) {
        int8_t m = -128;
        for (int s = 0; s < 4; s++) {
          int8_t v = conv[(f * oh + 2 * y + (s >> 1)) * ow + 2 * x + (s & 1)];
          if (v > m) m = v;
        }
        out[(f * ph + y) * pw + x] = m;
      }
}

static int rnd(int lo, int hi) { return lo + rand() % (hi - lo + 1); }

int main(void) {
  static int8_t in[CNN_MAX_IC * CNN_MAX_H * CNN_MAX_W], w[CNN_MAX_OC * CNN_MAX_IC * 9];
  static int8_t out_hls[CNN_MAX_OC * CNN_MAX_H * CNN_MAX_W], out_ref[CNN_MAX_OC * CNN_MAX_H * CNN_MAX_W];
  static int32_t b[CNN_MAX_OC];
  int errors = 0;

  // --- 1. random layers ---------------------------------------------------------------
  srand(20261218);
  for (int t = 0; t < 300; t++) {
    const int ih = rnd(3, CNN_MAX_H), iw = rnd(3, CNN_MAX_W), ic = rnd(1, CNN_MAX_IC), oc = rnd(1, CNN_MAX_OC);
    const int shift = rnd(0, 12), relu = rnd(0, 1), pool = rnd(0, 1);
    for (int i = 0; i < ic * ih * iw; i++) in[i] = (int8_t)rnd(-128, 127);
    for (int i = 0; i < oc * ic * 9; i++) w[i] = (int8_t)rnd(-128, 127);
    for (int i = 0; i < oc; i++) b[i] = rnd(-8192, 8191);
    const int n = oc * (pool ? ((ih - 2) / 2) * ((iw - 2) / 2) : (ih - 2) * (iw - 2));
    cnn_conv3x3(in, w, b, out_hls, ih, iw, ic, oc, shift, relu, pool);
    ref_layer(in, w, b, out_ref, ih, iw, ic, oc, shift, relu, pool);
    for (int i = 0; i < n; i++) {
      if (out_hls[i] != out_ref[i]) {
        if (errors < 5) printf("layer %d: out[%d] = %d, expected %d\n", t, i, out_hls[i], out_ref[i]);
        errors++;
      }
    }
  }
  printf("random layers: %s\n", errors ? "FAIL" : "300/300 match the reference");

  // --- 2. the MNIST network -------------------------------------------------------------
  static int8_t a1[8 * 13 * 13], a2[16 * 5 * 5];
  int mnist_ok = 0;
  for (int img = 0; img < MNIST_NUM_IMAGES; img++) {
    cnn_conv3x3(&mnist_images[img * 784], mnist_conv1_w, mnist_conv1_b, a1, 28, 28, 1, 8, MNIST_CONV1_SHIFT, 1, 1);
    cnn_conv3x3(a1, mnist_conv2_w, mnist_conv2_b, a2, 13, 13, 8, 16, MNIST_CONV2_SHIFT, 1, 1);
    int same = 1;
    for (int o = 0; o < 10; o++) {
      int32_t acc = mnist_fc_b[o];
      for (int i = 0; i < 400; i++) acc += a2[i] * mnist_fc_w[o * 400 + i];
      if (acc != mnist_ref_logits[img * 10 + o]) same = 0;
    }
    mnist_ok += same;
  }
  printf("MNIST network: logits bit-exact on %d/%d digits\n", mnist_ok, MNIST_NUM_IMAGES);
  if (mnist_ok != MNIST_NUM_IMAGES) errors++;

  printf("%s\n", errors ? "FAIL" : "PASS");
  return errors ? 1 : 0;
}
