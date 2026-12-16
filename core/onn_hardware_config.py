"""Physical-unit configuration for the independent hardware-oriented ONN."""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class HardwareConfig:
    # Illustrative component/design assumptions, NOT fitted hardware calibration.
    input_power_w: float = 10e-3      # total launched power per non-black image
    mesh_loss_db: float = 1.0        # lumped loss per mesh, supplied independently of N
    beamsplitter_error: float = 0.0  # Neurophox splitter-error parameter
    monitor_tap_depletion: bool = True
    tap_fraction: float = 0.10
    modulator_loss_db: float = 1.0
    responsivity_a_per_w: float = 0.8
    tia_gain_v_per_a: float = 1e4
    modulator_vpi_v: float = 4.0
    bias_phase_rad: float = math.pi / 2  # quadrature, not extinction
    feedback_sign: float = -1.0
    drive_limit_v: float = 2.0
    detector_bandwidth_hz: float = 1e6
    dark_current_a: float = 1e-9
    noise_density_a_per_sqrt_hz: float = 3e-12
    max_photocurrent_a: float = 1e-3
    feature_reference_current_a: float = 1e-5  # fixed electrical unit conversion
    log_current_floor_a: float = 1e-15

    def __post_init__(self):
        if self.monitor_tap_depletion is not True:
            raise ValueError("The paper model requires monitor tap depletion")
        values = asdict(self)
        if any(not math.isfinite(v) for v in values.values()):
            raise ValueError('Every hardware parameter must be finite')
        positive = ['input_power_w','responsivity_a_per_w','tia_gain_v_per_a',
                    'modulator_vpi_v','drive_limit_v','detector_bandwidth_hz',
                    'max_photocurrent_a','feature_reference_current_a','log_current_floor_a']
        if any(values[k] <= 0 for k in positive):
            raise ValueError('Powers, gains, bandwidth, limits and reference scales must be positive')
        if not 0 < self.tap_fraction < 1:
            raise ValueError('tap_fraction must be between zero and one')
        if self.feedback_sign not in (-1.0, 1.0):
            raise ValueError('feedback_sign must be -1 or +1')
        if min(self.mesh_loss_db,self.modulator_loss_db,self.dark_current_a,
               self.noise_density_a_per_sqrt_hz,self.beamsplitter_error) < 0:
            raise ValueError('Losses, currents, noise and error magnitudes cannot be negative')
        if self.log_current_floor_a >= self.max_photocurrent_a:
            raise ValueError('Log-current floor must be below detector saturation')

    @property
    def main_path_tap_transmission(self):
        return 1-self.tap_fraction

    def to_dict(self):
        return asdict(self)
