"""Central directional differences for a group of real optical phases."""
import tensorflow as tf


def phase_gradient(variables, loss_fn, eps, num_directions):
    """Estimate a gradient at the current phases and restore them exactly."""
    initial = [tf.identity(v) for v in variables]
    dtype = initial[0].dtype
    dimension = tf.add_n([tf.size(v) for v in initial])
    step = tf.cast(eps, dtype)
    accum = [tf.zeros_like(v) for v in initial]
    for _ in tf.range(num_directions):
        raw = [tf.random.normal(tf.shape(v), dtype=dtype) for v in initial]
        norm = tf.sqrt(tf.add_n([tf.reduce_sum(tf.square(d)) for d in raw]))
        direction = [tf.math.divide_no_nan(d, norm) for d in raw]
        for v, value, d in zip(variables, initial, direction):
            v.assign(value + step * d)
        _, plus = loss_fn()
        for v, value, d in zip(variables, initial, direction):
            v.assign(value - step * d)
        _, minus = loss_fn()
        for v, value in zip(variables, initial):
            v.assign(value)
        slope = tf.cast(plus - minus, dtype) / (2 * step)
        accum = [g + slope * d for g, d in zip(accum, direction)]
    scale = tf.cast(dimension, dtype) / tf.cast(num_directions, dtype)
    return [scale * g for g in accum]
