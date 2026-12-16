"""Independent, physical-unit coherent ONN with passive electro-optic activations.

E is a complex optical field in sqrt(W); |E|^2 is power in W. A tapped PD
and TIA drive a balanced MZI modulator. No optical amplification or hidden
sample-dependent normalization is applied between optical layers. Only mesh
phases are trained. Component defaults are design assumptions, not measured
calibration. Detector noise is excluded.
"""
import numpy as np
import tensorflow as tf
from neurophox.meshmodel import RectangularMeshModel
from neurophox.tensorflow.layers import MeshLayer
from core.onn_hardware_config import HardwareConfig



def encode_optical_fields(amplitudes, config):
    """Encode each nonzero image with fixed total launched power, in sqrt(W).

    This is input-modulator programming in electronics, not inter-layer AGC.
    Pixel values encode field amplitudes, not optical intensities.
    """
    a = np.asarray(amplitudes, dtype=np.complex64)
    power = np.sum(np.abs(a.astype(np.complex128))**2, axis=1, keepdims=True)
    factor = np.sqrt(config.input_power_w / np.maximum(power, 1e-30))
    return (a * factor).astype(np.complex64)


def optical_power(field):
    return tf.math.real(field * tf.math.conj(field))


class Photodiode:
    """Dark-subtracted photocurrent with fixed detector saturation."""
    def __init__(self, config):
        self.config = config

    def current(self, power_w):
        c = self.config
        signal = c.responsivity_a_per_w * tf.maximum(power_w, 0.)
        return tf.clip_by_value(signal, -c.max_photocurrent_a, c.max_photocurrent_a)


class HardwareElectroopticActivation(tf.keras.layers.Layer):
    def __init__(self, config, detector, **kwargs):
        super().__init__(trainable=False, **kwargs)
        self.config = config
        self.detector = detector

    def drive(self, field):
        c = self.config
        current = self.detector.current(c.tap_fraction * optical_power(field))
        voltage = tf.clip_by_value(c.tia_gain_v_per_a * current,
                                   -c.drive_limit_v, c.drive_limit_v)
        phase = c.bias_phase_rad + c.feedback_sign * np.pi * voltage / c.modulator_vpi_v
        return current, voltage, phase

    def call(self, field):
        c = self.config
        _, _, phase = self.drive(field)
        passive_amplitude = np.sqrt(c.main_path_tap_transmission * 10**(-c.modulator_loss_db/10))
        half = phase / 2
        # Same optical convention as a balanced MZI electro-optic modulator.
        transfer = tf.cast(passive_amplitude * tf.cos(half), field.dtype)
        transfer *= tf.complex(tf.cos(-half), tf.sin(-half))
        return transfer * field


class HardwarePhotonicLayer(tf.keras.Model):
    def __init__(self, n_ports, config, detector, **kwargs):
        super().__init__(**kwargs)
        self.n_ports = n_ports
        self.config = config
        self.mesh = MeshLayer(mesh_model=RectangularMeshModel(n_ports, bs_error=config.beamsplitter_error))
        self.detector = detector
        self.nl = HardwareElectroopticActivation(config, detector)

    def forward_linear(self, field):
        # Lumped passive attenuation, separate from ideal unitary interference.
        output = self.mesh(field)
        return tf.cast(10**(-self.config.mesh_loss_db/20), output.dtype) * output

    def call(self, field, training=False):
        return self.nl(self.forward_linear(field))


class HardwarePhotonicModel(tf.keras.Model):
    """Duck-compatible with the original AD/DD update helpers; independent model."""
    def __init__(self, n_ports, n_classes=10, n_layers=3, config=None,
                 feature_readout='centered', **kwargs):
        super().__init__(**kwargs)
        if n_ports < n_classes or n_layers < 1:
            raise ValueError('Need at least one layer and at least n_classes optical ports')
        self.config = config or HardwareConfig()
        if feature_readout != 'centered':
            raise ValueError('Expected centred feature readout')
        self.feature_readout = feature_readout
        self.n_ports, self.n_classes, self.n_layers = n_ports, n_classes, n_layers
        self.detector = Photodiode(self.config)
        self.all_layers = []
        for j in range(n_layers):
            layer = HardwarePhotonicLayer(n_ports, self.config, self.detector, name=f'hardware_layer_{j+1}')
            setattr(self, f'photonic_layer_{j}', layer)
            self.all_layers.append(layer)

    def call(self, field, training=False):
        for j, layer in enumerate(self.all_layers):
            field = layer.forward_linear(field)
            if j < self.n_layers-1:
                field = layer.nl(field)
        return field

    def current_features(self, current):
        """Electronic local readout only; never feeds back into optical fields."""
        features = current / self.config.feature_reference_current_a
        return features - tf.reduce_mean(features, axis=-1, keepdims=True)

    def forward_ff(self, field, i_layer, training=False):
        for j in range(int(i_layer)+1):
            layer = self.all_layers[j]
            field = layer.forward_linear(field)
            if j < int(i_layer):
                field = tf.stop_gradient(layer.nl(field))
        fraction = self.config.tap_fraction if int(i_layer) < self.n_layers-1 else 1.
        current = self.detector.current(fraction * optical_power(field))
        # Fixed electrical scale, not sample-dependent optical normalization.
        return self.current_features(current)

    def forward_bp(self, field, training=False):
        field = self(field, training=training)
        current = self.detector.current(optical_power(field))[:, :self.n_classes]
        # Electrical processing: CE(log I) gives probabilities I_c / sum_k I_k.
        # This removes the arbitrary ampere scale from logits, without optical gain.
        return tf.math.log(tf.maximum(current, self.config.log_current_floor_a))

    def phase_variables(self):
        return [v for layer in self.all_layers
                for v in (layer.mesh.theta, layer.mesh.phi, layer.mesh.gamma)]

    def power_diagnostics(self, inputs):
        """Deterministic, physical signal budget; does not update any parameters."""
        def summary(value):
            a = np.asarray(value, dtype=np.float64)
            return dict(mean=float(a.mean()), minimum=float(a.min()), maximum=float(a.max()))
        field = tf.convert_to_tensor(inputs, dtype=tf.complex64)
        report = []
        for j, layer in enumerate(self.all_layers):
            input_power = optical_power(field)
            field = layer.forward_linear(field)
            p = optical_power(field)
            row = dict(layer=j+1, input_total_power_w=summary(tf.reduce_sum(input_power,axis=1)),
                       mesh_output_total_power_w=summary(tf.reduce_sum(p,axis=1)),
                       mesh_output_per_port_power_w=summary(p))
            if j < self.n_layers-1:
                current, voltage, phase = layer.nl.drive(field)
                remaining = (self.config.main_path_tap_transmission * 10**(-self.config.modulator_loss_db/10)
                             * tf.cos(phase/2)**2 * p)
                row.update(monitor_current_a=summary(current), drive_voltage_v=summary(voltage),
                           bias_phase_rad=self.config.bias_phase_rad,
                           nonlinear_phase_std_rad=float(tf.math.reduce_std(phase)),
                           modulator_transmission=summary(tf.cos(phase/2)**2),
                           clipped_drive_fraction=float(tf.reduce_mean(tf.cast(tf.abs(voltage)>=self.config.drive_limit_v,tf.float32))),
                           activation_output_total_power_w=summary(tf.reduce_sum(remaining,axis=1)))
                scale = np.sqrt(self.config.main_path_tap_transmission*10**(-self.config.modulator_loss_db/10))
                field *= tf.cast(scale*tf.cos(phase/2),field.dtype)*tf.complex(tf.cos(-phase/2),tf.sin(-phase/2))
            report.append(row)
        return report
