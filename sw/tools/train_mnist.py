#!/usr/bin/env python3
"""Train the NeurISA MNIST network and export it as an INT8 model for the firmware.

Network (shaped for the NeurISA CNN accelerator: 3x3 kernels, fused ReLU and
2x2 max-pooling, shift-only requantisation):

    28x28x1 --conv3x3(8)+ReLU+maxpool2-->  13x13x8
            --conv3x3(16)+ReLU+maxpool2-->  5x5x16  (400 values)
            --dense(400->10)-------------->  10 logits

Quantisation (post-training, matched to the hardware):
    input     x_q = pixel >> 1                       (0..127)
    conv      y_q = act(sat8((sum(w_q * x_q) + b_q) >> shift))
    dense     logit = sum(w_q * x_q) + b_q            (INT32, argmax)
Weights INT8, biases and accumulators INT32. The integer model in this file is
bit-exact with the firmware's software path and the accelerator.

Data: the `mnist` npm package (10,000 MNIST digits as JSON, 1,000 per class).
The first 800 digits of each class train the network; the rest are held out.

usage:
    npm pack mnist@1.1.0 && tar -xzf mnist-1.1.0.tgz
    python3 sw/tools/train_mnist.py package/src/digits sw/app/mnist_demo/mnist_model.h
"""

import argparse
import json
import os

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

TRAIN_PER_CLASS = 800
NUM_FW_IMAGES = 20  # test images embedded in the firmware


# ----------------------------------------------------------------------------- data
def load_digits(digits_dir):
    xtr, ytr, xte, yte = [], [], [], []
    for d in range(10):
        with open(os.path.join(digits_dir, f"{d}.json")) as f:
            a = np.asarray(json.load(f)["data"], dtype=np.float64).reshape(-1, 28, 28)
        p = np.rint(a * 255.0).astype(np.int64)  # back to the 0..255 pixel grid
        xtr.append(p[:TRAIN_PER_CLASS]); ytr += [d] * TRAIN_PER_CLASS
        xte.append(p[TRAIN_PER_CLASS:]); yte += [d] * (len(p) - TRAIN_PER_CLASS)
    return (np.concatenate(xtr), np.array(ytr), np.concatenate(xte), np.array(yte))


def to_input(pixels):
    """Quantised network input x_q = pixel >> 1 and its float value."""
    xq = (pixels >> 1)[:, None, :, :]  # (N, 1, 28, 28), 0..127
    return xq, xq * (2.0 / 255.0)


# ----------------------------------------------------------------------------- float network
def conv_fwd(x, w, b):
    n, c, h, wd = x.shape
    cols = sliding_window_view(x, (3, 3), axis=(2, 3))  # (n, c, oh, ow, 3, 3)
    cols = cols.transpose(0, 2, 3, 1, 4, 5).reshape(n, h - 2, wd - 2, c * 9)
    out = cols @ w.reshape(w.shape[0], -1).T + b
    return out.transpose(0, 3, 1, 2), cols


def conv_bwd(dout, cols, w, x_shape, need_dx=True):
    n, f, oh, ow = dout.shape
    d = dout.transpose(0, 2, 3, 1).reshape(-1, f)
    dw = (d.T @ cols.reshape(-1, cols.shape[-1])).reshape(w.shape)
    db = d.sum(0)
    if not need_dx:
        return None, dw, db
    dcols = (d @ w.reshape(f, -1)).reshape(n, oh, ow, w.shape[1], 3, 3)
    dx = np.zeros(x_shape)
    for i in range(3):
        for j in range(3):
            dx[:, :, i:i + oh, j:j + ow] += dcols[..., i, j].transpose(0, 3, 1, 2)
    return dx, dw, db


def pool_fwd(x):  # 2x2 max, floor
    n, c, h, w = x.shape
    h2, w2 = h // 2, w // 2
    xc = x[:, :, :2 * h2, :2 * w2].reshape(n, c, h2, 2, w2, 2)
    out = xc.max(axis=(3, 5))
    mask = xc == out[:, :, :, None, :, None]
    return out, mask


def pool_bwd(dout, mask, x_shape):
    n, c, h, w = x_shape
    h2, w2 = h // 2, w // 2
    d = mask * dout[:, :, :, None, :, None]
    d = d / np.maximum(mask.sum(axis=(3, 5), keepdims=True), 1)
    dx = np.zeros(x_shape)
    dx[:, :, :2 * h2, :2 * w2] = d.reshape(n, c, 2 * h2, 2 * w2)
    return dx


def forward(p, x):
    z1, c1 = conv_fwd(x, p["w1"], p["b1"]); a1 = np.maximum(z1, 0); p1, m1 = pool_fwd(a1)
    z2, c2 = conv_fwd(p1, p["w2"], p["b2"]); a2 = np.maximum(z2, 0); p2, m2 = pool_fwd(a2)
    f = p2.reshape(len(x), -1)  # [channel][row][col], the accelerator's output layout
    logits = f @ p["w3"].T + p["b3"]
    return logits, (x, z1, c1, a1, p1, m1, z2, c2, a2, p2, m2, f)


def backward(p, cache, logits, y):
    x, z1, c1, a1, p1, m1, z2, c2, a2, p2, m2, f = cache
    n = len(y)
    pr = np.exp(logits - logits.max(1, keepdims=True))
    pr /= pr.sum(1, keepdims=True)
    loss = -np.log(pr[np.arange(n), y] + 1e-12).mean()
    d = pr.copy(); d[np.arange(n), y] -= 1.0; d /= n
    g = {"w3": d.T @ f, "b3": d.sum(0)}
    dp2 = (d @ p["w3"]).reshape(p2.shape)
    dz2 = pool_bwd(dp2, m2, a2.shape) * (z2 > 0)
    dp1, g["w2"], g["b2"] = conv_bwd(dz2, c2, p["w2"], p1.shape)
    dz1 = pool_bwd(dp1, m1, a1.shape) * (z1 > 0)
    _, g["w1"], g["b1"] = conv_bwd(dz1, c1, p["w1"], x.shape, need_dx=False)
    return loss, g


def shift_batch(xb, rng, max_shift=2):
    """Random translation by up to max_shift pixels (zero fill)."""
    n = len(xb)
    pad = np.pad(xb, ((0, 0), (0, 0), (max_shift, max_shift), (max_shift, max_shift)))
    out = np.empty_like(xb)
    dy = rng.integers(0, 2 * max_shift + 1, n)
    dx = rng.integers(0, 2 * max_shift + 1, n)
    for i in range(n):
        out[i] = pad[i, :, dy[i]:dy[i] + 28, dx[i]:dx[i] + 28]
    return out


def train(xtr, ytr, epochs, seed=0):
    rng = np.random.default_rng(seed)
    p = {
        "w1": rng.normal(0, np.sqrt(2 / 9), (8, 1, 3, 3)), "b1": np.zeros(8),
        "w2": rng.normal(0, np.sqrt(2 / 72), (16, 8, 3, 3)), "b2": np.zeros(16),
        "w3": rng.normal(0, np.sqrt(1 / 400), (10, 400)), "b3": np.zeros(10),
    }
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    step, bs = 0, 64
    for ep in range(epochs):
        lr = 2e-3 * (0.5 ** (ep // 4))
        order = rng.permutation(len(xtr))
        tot = 0.0
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            xb = shift_batch(xtr[idx], rng)
            logits, cache = forward(p, xb)
            loss, g = backward(p, cache, logits, ytr[idx])
            tot += loss * len(idx)
            step += 1
            for k in p:  # Adam
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
                mh = m[k] / (1 - 0.9 ** step)
                vh = v[k] / (1 - 0.999 ** step)
                p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
        print(f"  epoch {ep + 1:2d}/{epochs}: loss {tot / len(order):.4f}")
    return p


# ----------------------------------------------------------------------------- integer model
def sat8(v):
    return np.clip(v, -128, 127)


def conv_int(x, w):
    n, c, h, wd = x.shape
    cols = sliding_window_view(x, (3, 3), axis=(2, 3)).transpose(0, 2, 3, 1, 4, 5)
    cols = cols.reshape(n, h - 2, wd - 2, c * 9)
    return (cols @ w.reshape(w.shape[0], -1).T).transpose(0, 3, 1, 2)


def pool_int(x):
    n, c, h, w = x.shape
    h2, w2 = h // 2, w // 2
    return x[:, :, :2 * h2, :2 * w2].reshape(n, c, h2, 2, w2, 2).max(axis=(3, 5))


def int_forward(q, xq):
    """Bit-exact model of the firmware / accelerator arithmetic (int64 throughout)."""
    y1 = sat8((conv_int(xq, q["w1"]) + q["b1"][None, :, None, None]) >> q["sh1"])
    p1 = pool_int(np.maximum(y1, 0))
    y2 = sat8((conv_int(p1, q["w2"]) + q["b2"][None, :, None, None]) >> q["sh2"])
    p2 = pool_int(np.maximum(y2, 0))
    return p2.reshape(len(xq), -1) @ q["w3"].T + q["b3"]


def quantise(p, x_cal):
    """Post-training quantisation with power-of-two requantisation shifts."""
    s_x = 2.0 / 255.0
    _, cache = forward(p, x_cal)
    a1, a2 = cache[3], cache[8]

    def layer(w, b, s_in, act):
        s_out = np.percentile(act, 99.99) / 127.0           # activation scale
        s_w_min = np.abs(w).max() / 127.0                    # no weight clipping
        shift = int(np.floor(np.log2(s_out / (s_in * s_w_min))))
        shift = max(shift, 0)
        s_w = s_out / (s_in * 2.0 ** shift)
        if s_w < s_w_min:                                    # only if shift was clamped
            s_w = s_w_min
            s_out = s_in * s_w * 2.0 ** shift
        wq = np.clip(np.rint(w / s_w), -128, 127).astype(np.int64)
        bq = np.rint(b / (s_in * s_w)).astype(np.int64)
        return wq, bq, shift, s_in * s_w * 2.0 ** shift

    q = {}
    q["w1"], q["b1"], q["sh1"], s_a1 = layer(p["w1"], p["b1"], s_x, a1)
    q["w2"], q["b2"], q["sh2"], s_a2 = layer(p["w2"], p["b2"], s_a1, a2)
    s_w3 = np.abs(p["w3"]).max() / 127.0
    q["w3"] = np.clip(np.rint(p["w3"] / s_w3), -128, 127).astype(np.int64)
    q["b3"] = np.rint(p["b3"] / (s_a2 * s_w3)).astype(np.int64)
    return q


# ----------------------------------------------------------------------------- export
def c_array(ctype, name, values, per_line=16, align=False):
    vals = [str(int(v)) for v in np.asarray(values).reshape(-1)]
    lines = [", ".join(vals[i:i + per_line]) for i in range(0, len(vals), per_line)]
    attr = " __attribute__((aligned(4)))" if align else ""
    return f"static const {ctype} {name}[{len(vals)}]{attr} = {{\n  " + ",\n  ".join(lines) + "\n};\n"


def export(path, q, images, labels, logits, idx, acc_float, acc_int, n_test):
    with open(path, "w") as f:
        f.write("// =============================================================================\n")
        f.write("// NeurISA MNIST model - generated by sw/tools/train_mnist.py, do not edit\n")
        f.write("// =============================================================================\n")
        f.write("// 28x28x1 -> conv3x3(8)+ReLU+maxpool -> 13x13x8 -> conv3x3(16)+ReLU+maxpool\n")
        f.write("//         -> 5x5x16 -> dense(400->10)\n")
        f.write(f"// held-out accuracy on {n_test} MNIST digits: float {acc_float * 100:.2f} %, "
                f"INT8 {acc_int * 100:.2f} %\n")
        f.write("// layouts: conv weights [oc][ic][3][3], dense weights [10][400], images [28][28]\n")
        f.write("// =============================================================================\n\n")
        f.write("#ifndef MNIST_MODEL_H\n#define MNIST_MODEL_H\n\n#include <stdint.h>\n\n")
        f.write(f"#define MNIST_CONV1_SHIFT {q['sh1']}\n#define MNIST_CONV2_SHIFT {q['sh2']}\n")
        f.write(f"#define MNIST_NUM_IMAGES  {len(images)}\n\n")
        f.write(c_array("int8_t", "mnist_conv1_w", q["w1"], 9, True))
        f.write(c_array("int32_t", "mnist_conv1_b", q["b1"], 8))
        f.write(c_array("int8_t", "mnist_conv2_w", q["w2"], 18, True))
        f.write(c_array("int32_t", "mnist_conv2_b", q["b2"], 8))
        f.write(c_array("int8_t", "mnist_fc_w", q["w3"], 20, True))
        f.write(c_array("int32_t", "mnist_fc_b", q["b3"], 10))
        f.write(f"\n// held-out test digits {list(map(int, idx))} (quantised pixels, 0..127)\n")
        f.write(c_array("int8_t", "mnist_images", images, 28, True))
        f.write(c_array("uint8_t", "mnist_labels", labels, 20))
        f.write("// logits of the integer model for these digits, for bit-exact checking\n")
        f.write(c_array("int32_t", "mnist_ref_logits", logits, 10))
        f.write("\n#endif // MNIST_MODEL_H\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("digits_dir")
    ap.add_argument("out_header")
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()

    xtr_p, ytr, xte_p, yte = load_digits(args.digits_dir)
    xtr_q, xtr = to_input(xtr_p)
    xte_q, xte = to_input(xte_p)
    print(f"data: {len(ytr)} training, {len(yte)} held-out digits")

    p = train(xtr, ytr, args.epochs)
    acc_float = (forward(p, xte)[0].argmax(1) == yte).mean()

    q = quantise(p, xtr[::4])
    logits_te = int_forward(q, xte_q)
    acc_int = (logits_te.argmax(1) == yte).mean()
    print(f"held-out accuracy: float {acc_float * 100:.2f} %, INT8 {acc_int * 100:.2f} %")
    print(f"shifts: conv1 {q['sh1']}, conv2 {q['sh2']}")

    # firmware digits: a fixed pseudo-random sample of the held-out set (not selected by result)
    idx = np.sort(np.random.default_rng(2026).choice(len(yte), NUM_FW_IMAGES, replace=False))
    fw_logits = logits_te[idx]
    assert np.abs(fw_logits).max() < 2 ** 31
    export(args.out_header, q, xte_q[idx, 0], yte[idx], fw_logits, idx, acc_float, acc_int, len(yte))
    print(f"firmware digits: labels {list(map(int, yte[idx]))}, "
          f"INT8 predictions {list(map(int, fw_logits.argmax(1)))}")
    print(f"wrote {args.out_header}")


if __name__ == "__main__":
    main()
