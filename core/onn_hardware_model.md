# Optical neural network

The paper uses a quasi-static simulation of three 196-port rectangular
Neurophox meshes. Each mesh has 19,110 Mach–Zehnder interferometers and
196 output phases, giving 115,248 trainable phases across the three layers.
The [nominal settings](../configs/onn_hardware_nominal.json) are simulation
assumptions. The [training script](../onn/train_onn_hardware.py) uses the
[hardware model](core_onn_hardware.py) for all four methods.

## Optical signal path

1. Average each 28 × 28 image to 14 × 14 and encode its pixels as field
   amplitudes. Normalize each non-black input to 10 mW total optical power.
   Black images remain dark. There is no power normalization between layers.
2. Apply a coherent mesh transformation followed by 1 dB of mesh loss.
3. At each hidden output, tap 10% of the power for a detector with 0.8 A/W
   responsivity. The simulation subtracts dark current, caps photocurrent at
   1 mA and excludes detector noise. A 10,000 V/A amplifier drives the
   modulator with voltage clipped to ±2 V.
4. Multiply the remaining field by
   \`sqrt(η) cos(φ/2) exp(−iφ/2)\`, where η accounts for 1 dB modulator
   insertion loss and \`φ = π/2 − πV/Vπ\` with Vπ = 4 V.
5. Detect the full output of the last mesh.

## Electrical readout

BP uses the first ten detector currents as class channels and computes
cross-entropy on their logarithms with a numerical floor of 10⁻¹⁵ A.

FF divides each layer’s monitor or output currents by 10 µA, subtracts the
mean across channels and L2-normalizes the resulting vector. Each layer
classifies by cosine similarity to fixed simplex prototypes. The final
prediction uses majority voting with the last layer breaking ties.
