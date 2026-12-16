"""Reference geometry for a signed electronic ONN readout (NumPy only)."""
import numpy as np


def centered_simplex_references(dimension, classes, rng=None):
    """Unit regular simplex entirely perpendicular to the common-mode vector.

    Rows are classes: their centroid is zero, each row sums to zero across
    detector channels, and distinct rows have inner product -1/(classes-1).
    A private RNG leaves the model/optical initialization RNG untouched.
    """
    if classes < 2 or dimension < classes:
        raise ValueError('Require dimension >= classes >= 2')
    rng = np.random.default_rng() if rng is None else rng
    # Helmert columns form an orthonormal basis of the class contrast space.
    helmert = np.zeros((classes, classes-1), dtype=np.float64)
    for j in range(classes-1):
        scale = np.sqrt((j+1)*(j+2))
        helmert[:j+1, j] = 1/scale
        helmert[j+1, j] = -(j+1)/scale
    simplex = np.sqrt(classes/(classes-1))*helmert
    # Random orientation inside the detector-channel zero-sum subspace.
    trial = rng.standard_normal((dimension, classes-1))
    trial -= trial.mean(axis=0, keepdims=True)
    basis, _ = np.linalg.qr(trial, mode='reduced')
    refs = (simplex @ basis.T).astype(np.float32)
    check_centered_simplex(refs)
    return refs


def check_centered_simplex(refs, atol=2e-6):
    refs = np.asarray(refs, dtype=np.float64)
    classes, dimension = refs.shape
    if classes < 2 or dimension < classes or not np.isfinite(refs).all():
        raise ValueError('Invalid simplex dimensions or nonfinite references')
    gram = np.full((classes, classes), -1/(classes-1))
    np.fill_diagonal(gram, 1.)
    if not (np.allclose(refs @ refs.T, gram, atol=atol, rtol=0)
            and np.allclose(refs.mean(axis=0), 0., atol=atol, rtol=0)
            and np.allclose(refs.sum(axis=1), 0., atol=atol, rtol=0)):
        raise ValueError('References must be a regular simplex in the zero-channel-sum subspace')


def center_features_numpy(features, normalize=False, epsilon=1e-12):
    """Reference electronic centring, with optional TF-compatible L2 scaling.

    The mean is across detector channels within each sample, never over the
    dataset. epsilon bounds squared norm, matching tf.math.l2_normalize.
    """
    features = np.asarray(features)
    centered = features-features.mean(axis=-1, keepdims=True)
    if normalize:
        centered = centered/np.sqrt(np.maximum(np.sum(centered**2, axis=-1, keepdims=True), epsilon))
    return centered


def feature_center_metrics(features, refs, labels):
    """Report original and circular offsets without fitting the plot to data."""
    features = np.asarray(features, dtype=np.float64)
    refs = np.asarray(refs, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    data_center = features.mean(axis=0)
    reference_center = refs.mean(axis=0)
    weights = np.bincount(labels, minlength=len(refs))/len(labels)
    weighted_center = weights @ refs
    angles = np.arange(len(refs))*2*np.pi/len(refs)
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    transform = np.linalg.pinv(refs-reference_center) @ circle
    return dict(original_center_offset=float(np.linalg.norm(data_center-reference_center)),
                circular_center_offset=float(np.linalg.norm((data_center-reference_center) @ transform)),
                label_weighted_center_offset=float(np.linalg.norm(data_center-weighted_center)),
                max_abs_channel_mean=float(np.abs(features.mean(axis=1)).max()),
                data_center=data_center.tolist(),reference_center=reference_center.tolist())
