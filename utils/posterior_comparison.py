import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.stats import gaussian_kde


def waveform_mismatch(waveform_generator, interferometers, injected, recovered):
    """Compute 1 minus the PSD-weighted match of two detector-projected waveforms."""
    injected_polarizations = waveform_generator.frequency_domain_strain(injected)
    recovered_polarizations = waveform_generator.frequency_domain_strain(recovered)
    cross = injected_norm = recovered_norm = 0.0
    for ifo in interferometers:
        h_injected = ifo.get_detector_response(injected_polarizations, injected)
        h_recovered = ifo.get_detector_response(recovered_polarizations, recovered)
        cross += np.real(ifo.template_template_inner_product(h_injected, h_recovered))
        injected_norm += np.real(ifo.optimal_snr_squared(h_injected))
        recovered_norm += np.real(ifo.optimal_snr_squared(h_recovered))
    products = [cross, injected_norm, recovered_norm]
    if not np.isfinite(products).all() or min(injected_norm, recovered_norm) <= 0:
        raise ValueError("Waveform mismatch requires finite waveforms with positive network norms.")
    return 1.0 - np.clip(cross / np.sqrt(injected_norm * recovered_norm), -1.0, 1.0)


def histogram_overlap_kl(reference, samples, weights, *, limits, bins=64):
    """Estimate marginal overlap and KL(reference || model) on common bins."""
    p = np.histogram(reference, bins=bins, range=limits)[0] / len(reference)
    q = np.histogram(samples, bins=bins, range=limits, weights=weights)[0]
    q /= q.sum()
    return np.minimum(p, q).sum(), rel_entr(p, q).sum()


def joint_overlap_kl(reference, samples, weights, num_evaluation_draws=4096):
    """Estimate overlap and forward KL of the joint KDEs, using weighted model draws."""
    # A and B's times plus delta_t_AB are linearly dependent. Keep the two
    # coordinates sampled by Dingo and Dynesty when fitting the joint density.
    reference = reference.drop(columns="geocent_time_B", errors="ignore")
    samples = samples[reference.columns]
    shared_constants = [
        column for column in reference
        if reference[column].nunique() == samples[column].nunique() == 1
        and reference[column].iloc[0] == samples[column].iloc[0]
    ]
    reference = reference.drop(columns=shared_constants)
    samples = samples[reference.columns]
    if reference.shape[1] == 0:
        return 1.0, 0.0

    p = gaussian_kde(reference.to_numpy().T)
    q = gaussian_kde(samples.to_numpy().T, weights=weights)
    points = p.resample(num_evaluation_draws, seed=0)
    log_ratio = q.logpdf(points) - p.logpdf(points)
    # Integrate min(p, q) and p log(p / q) by drawing from p.
    return np.exp(np.minimum(log_ratio, 0.0)).mean(), max(0.0, -log_ratio.mean())


def reference_prior_violations(reference, prior):
    """Mark reference draws outside the hard bounds of the comparison prior."""
    violations = pd.DataFrame(index=reference.index)
    for column, bound in prior.items():
        if column in reference and hasattr(bound, "minimum") and hasattr(bound, "maximum"):
            violations[column] = ~reference[column].between(bound.minimum, bound.maximum)
    return violations
