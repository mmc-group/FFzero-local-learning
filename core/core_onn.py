import os
import glob as _glob
import sysconfig as _sysconfig

# ── Must be set BEFORE tensorflow is imported ─────────────────────────────────
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# The pip CUDA toolkit keeps libdevice and ptxas inside site-packages.
_cuda_roots = [
    os.path.join(_sysconfig.get_path("purelib"), "nvidia", "cuda_nvcc"),
    "/usr/local/cuda",
    *sorted(_glob.glob("/usr/local/cuda-*"), reverse=True),
    "/usr/lib/cuda",
    "/opt/cuda",
]
_xla_flags = os.environ.get("XLA_FLAGS", "")
if "--xla_gpu_cuda_data_dir" not in _xla_flags:
    for _root in _cuda_roots:
        if os.path.isfile(os.path.join(_root, "nvvm", "libdevice", "libdevice.10.bc")):
            os.environ["XLA_FLAGS"] = f"{_xla_flags} --xla_gpu_cuda_data_dir={_root}".strip()
            break

import numpy as np
import tensorflow as tf
from core.onn_dd import phase_gradient
from tensorflow.keras.datasets import mnist
    

def load_data(crop_size=5, n_classes=5):
    assert 1 <= n_classes <= 10, "MNIST has 10 classes (0-9)"
    assert 1 <= crop_size <= 28, "MNIST images are 28×28; crop_size must be ≤ 28"

    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    mask_tr = y_train < n_classes
    mask_ts = y_test  < n_classes
    x_train, y_train = x_train[mask_tr], y_train[mask_tr]
    x_test,  y_test  = x_test[mask_ts],  y_test[mask_ts]

    def transform(x):
        x_f = x.astype(np.float32) / 255.0            # (N, 28, 28)

        if crop_size < 28:
            c     = 14                                 # centre of 28-px image
            half  = crop_size // 2
            extra = crop_size % 2                      # 1 if odd, 0 if even
            x_f   = x_f[:, c - half : c + half + extra,
                            c - half : c + half + extra]

        flat = x_f.reshape(-1, crop_size * crop_size)  # (N, crop_size²)

        # Per-sample peak normalisation
        amax = flat.max(axis=1, keepdims=True).clip(min=1e-8)
        flat = flat / amax

        # Complex encoding: amplitude = pixel, phase = 0
        return flat.astype(np.complex64)

    xtr = transform(x_train)
    ytr = tf.one_hot(y_train, n_classes).numpy().astype(np.float32)
    xts = transform(x_test)
    yts = tf.one_hot(y_test,  n_classes).numpy().astype(np.float32)

    return xtr, ytr, xts, yts


@tf.function
def majority_vote_tiebreak(preds_early, last_scores):
    last = tf.argmax(last_scores, axis=1, output_type=tf.int32)
    predictions = tf.concat([tf.cast(preds_early, tf.int32), last[:, None]], axis=1)
    counts = tf.reduce_sum(tf.one_hot(predictions, tf.shape(last_scores)[1], dtype=tf.int32), axis=1)
    maximum = tf.reduce_max(counts, axis=1, keepdims=True)
    tied = tf.reduce_sum(tf.cast(counts == maximum, tf.int32), axis=1) > 1
    return tf.where(tied, last, tf.argmax(counts, axis=1, output_type=tf.int32))


def make_train_step_ffad(model, layer_idx, ref, optimizer):
    ref        = tf.convert_to_tensor(ref, dtype=tf.float32)
    theta      = model.all_layers[layer_idx].mesh.theta
    phi        = model.all_layers[layer_idx].mesh.phi
    gamma        = model.all_layers[layer_idx].mesh.gamma
    train_vars = (theta, phi, gamma)

    @tf.function(reduce_retracing=True, jit_compile=False)
    def train_step(xb, yb):
        true = tf.argmax(yb, axis=1, output_type=tf.int32)
        with tf.GradientTape() as tape:
            out      = model.forward_ff(xb, int(layer_idx), training=True)
            out      = tf.math.l2_normalize(out, axis=1)
            cos_sim  = tf.matmul(out, ref, transpose_b=True)
            true_sim = tf.reduce_sum(cos_sim * yb, axis=1)
            loss     = tf.reduce_mean(1.0 - true_sim) # before

        grads = tape.gradient(loss, train_vars)
        grads = [tf.zeros_like(v) if g is None else g
                 for g, v in zip(grads, train_vars)]
        with tf.device(train_vars[0].device):
            optimizer.apply_gradients(zip(grads, train_vars))
        return loss, cos_sim, true

    return train_step

@tf.function(reduce_retracing=True)
def directional_derivative_ff(eps, lr, num_directions, x, y, refs, model, i_layer):
    layer = model.all_layers[i_layer]
    theta = layer.mesh.theta
    phi   = layer.mesh.phi
    gamma   = layer.mesh.gamma

    def loss_fn():
        z        = model.forward_ff(x, i_layer)
        z        = tf.math.l2_normalize(z, axis=1)
        cos_sim  = tf.matmul(z, refs, transpose_b=True)
        true_sim = tf.reduce_sum(cos_sim * y, axis=1)
        y_pred   = tf.argmax(cos_sim, axis=1, output_type=tf.int32)
        loss     = tf.reduce_mean(1.0 - true_sim)

        return y_pred, loss

    y_pred, original_loss = loss_fn()

    # All three estimates use the same unmodified mesh.
    phases = (theta, phi, gamma)
    gradients = [phase_gradient([v], loss_fn, eps, num_directions)[0] for v in phases]
    for v, gradient in zip(phases, gradients):
        v.assign_sub(tf.cast(lr, v.dtype) * gradient)

    return y_pred, original_loss

@tf.function(reduce_retracing=True)
def directional_derivative_bp(eps, lr, num_directions, x, y, model):

    # pick the layer + vars (your in-situ variables)
    all_vars = []
    for layer in model.all_layers:
        all_vars.append(layer.mesh.theta)
        all_vars.append(layer.mesh.phi)
        all_vars.append(layer.mesh.gamma)

    def loss_fn():
        out  = model.forward_bp(x, training=False)
        y_pred = tf.argmax(out, axis=1, output_type=tf.int32)
        loss = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(labels=y, logits=out))
        
        return y_pred, loss
    
    y_pred, original_loss = loss_fn()
    # BP uses one joint direction across all meshes.
    gradients = phase_gradient(all_vars, loss_fn, eps, num_directions)
    for v, gradient in zip(all_vars, gradients):
        v.assign_sub(tf.cast(lr, v.dtype) * gradient)

    return y_pred, original_loss


def make_train_step_bpad(model, optimizer):
    """
    Returns a compiled train_step that shares the optimizer across calls.
    The optimizer must be created BEFORE this function is called and
    passed in — this avoids re-creating Adam slots on each step.
    """
    train_vars = []
    for layer in model.all_layers:
        train_vars.append(layer.mesh.theta)
        train_vars.append(layer.mesh.phi)
        train_vars.append(layer.mesh.gamma)

    # Use input_signature to prevent retracing for different batch sizes
    # (the last batch may be smaller — reduce_retracing handles this)
    @tf.function(reduce_retracing=True, jit_compile=False)
    def train_step(x_b, y_b):
        with tf.GradientTape() as tape:
            out  = model.forward_bp(x_b, training=True)
            loss = tf.reduce_mean(
                tf.nn.softmax_cross_entropy_with_logits(labels=y_b, logits=out))
        grads = tape.gradient(loss, train_vars)
        grads = [tf.zeros_like(v) if g is None else g
                 for g, v in zip(grads, train_vars)]
        with tf.device(train_vars[0].device):
            optimizer.apply_gradients(zip(grads, train_vars))
        y_pred = tf.argmax(out, axis=1, output_type=tf.int32)
        return loss, y_pred

    return train_step


# ============================================================
# Save model parameters
# ============================================================
def save_model(model, simplex_refs, path="model.npz"):
    """
    Save all mesh theta/phi phases and simplex references to a .npz file.

    Parameters
    ----------
    model        : trained HardwarePhotonicModel
    simplex_refs : tf.Tensor  (L, C, D)
    path         : output file path  (e.g. "run1/model.npz")
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arrays = {}
    for li, layer in enumerate(model.all_layers):
        arrays[f"theta_{li}"] = layer.mesh.theta.numpy()
        arrays[f"phi_{li}"]   = layer.mesh.phi.numpy()
        arrays[f"gamma_{li}"]   = layer.mesh.gamma.numpy()
    if simplex_refs is not None:
        arrays["simplex_refs"] = (simplex_refs.numpy()
                                  if hasattr(simplex_refs, "numpy")
                                  else np.array(simplex_refs))
    np.savez(path, **arrays)
    print(f"  ✓  model saved → {path}  (refs={'yes' if simplex_refs is not None else 'none'})")
