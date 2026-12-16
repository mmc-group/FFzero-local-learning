"""Training loops shared by the four optical methods."""
import tensorflow as tf
from core.core_onn import (directional_derivative_bp, directional_derivative_ff,
                           make_train_step_bpad, make_train_step_ffad)


def make_adam(lr, device):
    """Keep Adam state on the selected device; avoid Keras 2 XLA GPU-0 capture."""
    import inspect
    kwargs = {'learning_rate': lr}
    if 'jit_compile' in inspect.signature(tf.keras.optimizers.Adam).parameters:
        kwargs['jit_compile'] = False
    with tf.device(device):
        return tf.keras.optimizers.Adam(**kwargs)


def train_model(model, x_train, y_train, opt, refs, epoch_callback=None):

    epochs  = opt['epochs']
    batch_size  = opt['batch_size']
    lr = opt['lr']
    DEVICE  = f"/GPU:{opt['device']}"

    ds = (tf.data.Dataset.from_tensor_slices((x_train, y_train))
          .shuffle(min(len(x_train), 10000))
          .batch(batch_size, drop_remainder=False)
          .prefetch(tf.data.AUTOTUNE))

    if opt['solver'] == 'bp_ad':

        acc_history  = []
        loss_history = []

        loss_m    = tf.keras.metrics.Mean()
        train_acc = tf.keras.metrics.Accuracy(name="train_acc")

        optimizer = make_adam(lr, DEVICE)
        train_step = make_train_step_bpad(model, optimizer)

        for ep in range(1, epochs + 1):
            loss_m.reset_state()
            train_acc.reset_state()

            for xb, yb in ds:
                with tf.device(DEVICE):
                    xb_d = tf.identity(xb)
                    yb_d = tf.identity(yb)

                with tf.device(DEVICE):
                    loss, y_pred = train_step(xb_d, yb_d)

                true = tf.argmax(yb_d, axis=1, output_type=tf.int32)
                loss_m.update_state(loss)
                train_acc.update_state(true, y_pred)

            acc_history.append(float(train_acc.result()))
            loss_history.append(float(loss_m.result()))
            if epoch_callback is not None:
                epoch_callback(None, ep, acc_history[-1], loss_history[-1])

            print(f"  Epoch {ep:02d}/{epochs}  "
                f"loss={loss_history[-1]:.4f}  "
                f"acc={acc_history[-1]:.4f}")
        
    elif opt['solver'] == 'bp_dd':

        acc_history  = []
        loss_history = []

        loss_m    = tf.keras.metrics.Mean()
        train_acc = tf.keras.metrics.Accuracy(name="train_acc")

        for ep in range(1, epochs + 1):
            loss_m.reset_state()
            train_acc.reset_state()

            for xb, yb in ds:
                with tf.device(DEVICE):
                    xb_d = tf.identity(xb)
                    yb_d = tf.identity(yb)

                y_pred, loss = directional_derivative_bp(opt['eps'], lr, opt['num_directions'], xb, yb, model)

                true = tf.argmax(yb_d, axis=1, output_type=tf.int32)
                loss_m.update_state(loss)
                train_acc.update_state(true, y_pred)

            acc_history.append(float(train_acc.result()))
            loss_history.append(float(loss_m.result()))
            if epoch_callback is not None:
                epoch_callback(None, ep, acc_history[-1], loss_history[-1])

            print(f"  Epoch {ep:02d}/{epochs}  "
                f"loss={loss_history[-1]:.4f}  "
                f"acc={acc_history[-1]:.4f}")
            
    elif opt['solver'] == 'ff_ad':

        acc_history  = {}
        loss_history = {}

        for layer_idx in range(len(model.all_layers)):
            acc_history[layer_idx]  = []
            loss_history[layer_idx] = []

            ref        = refs[layer_idx]
            optimizer  = make_adam(lr, DEVICE)
            train_step = make_train_step_ffad(model, layer_idx, ref, optimizer)

            loss_m = tf.keras.metrics.Mean()
            acc_m  = tf.keras.metrics.SparseCategoricalAccuracy()

            print(f"\n>>> Training Layer {layer_idx+1}/{len(model.all_layers)}")

            for ep in range(1, epochs + 1):
                loss_m.reset_state()
                acc_m.reset_state()

                for xb, yb in ds:
                    with tf.device(DEVICE):
                        xb = tf.identity(xb)
                        yb = tf.identity(yb)
                    with tf.device(DEVICE):
                        loss, cos_sim, true = train_step(xb, yb)
                    loss_m.update_state(loss)
                    acc_m.update_state(true, cos_sim)

                acc_history[layer_idx].append(float(acc_m.result()))
                loss_history[layer_idx].append(float(loss_m.result()))
                if epoch_callback is not None:
                    epoch_callback(layer_idx, ep, acc_history[layer_idx][-1], loss_history[layer_idx][-1])

                print(f"  Epoch {ep:02d}/{epochs}  "
                    f"loss={loss_history[layer_idx][-1]:.4f}  "
                    f"acc={acc_history[layer_idx][-1]:.4f}")
                
    elif opt['solver'] == 'ff_dd':

        acc_history  = {}
        loss_history = {}

        for layer_idx in range(len(model.all_layers)):
            acc_history[layer_idx]  = []
            loss_history[layer_idx] = []

            ref        = refs[layer_idx]
            train_loss = tf.keras.metrics.Mean(name="train_loss")
            train_acc  = tf.keras.metrics.Accuracy(name="train_acc")

            print(f"\n>>> Training Layer {layer_idx+1}/{len(model.all_layers)}")

            for ep in range(1, epochs + 1):
                train_loss.reset_state()
                train_acc.reset_state()

                for xb, yb in ds:
                    with tf.device(DEVICE):
                        xb_d = tf.identity(xb)
                        yb_d = tf.identity(yb)

                    true   = tf.argmax(yb_d, axis=1, output_type=tf.int32)
                    y_pred, loss = directional_derivative_ff(opt['eps'], lr, opt['num_directions'], xb_d, yb_d, ref, model, layer_idx)

                    train_loss.update_state(loss)
                    train_acc.update_state(true, y_pred)

                acc_history[layer_idx].append(float(train_acc.result()))
                loss_history[layer_idx].append(float(train_loss.result()))
                if epoch_callback is not None:
                    epoch_callback(layer_idx, ep, acc_history[layer_idx][-1], loss_history[layer_idx][-1])

                print(f"  Epoch {ep:02d}/{epochs}  "
                    f"loss={loss_history[layer_idx][-1]:.4f}  "
                    f"acc={acc_history[layer_idx][-1]:.4f}")

    return acc_history, loss_history
