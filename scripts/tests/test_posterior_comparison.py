import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from utils.posterior_comparison import histogram_overlap_kl, joint_overlap_kl, waveform_mismatch


class PosteriorComparisonTests(unittest.TestCase):
    def test_waveform_mismatch_normalizes_the_signed_network_inner_product(self):
        def detector(weights):
            def inner(a, b):
                return np.vdot(a, weights * b)

            return SimpleNamespace(
                get_detector_response=lambda wave, params: wave,
                template_template_inner_product=inner,
                optimal_snr_squared=lambda wave: inner(wave, wave),
            )

        generator = SimpleNamespace(frequency_domain_strain=lambda params: params["wave"])
        detectors = [detector(np.array([1, 1])), detector(np.array([3, 1]))]
        injected = {"wave": np.array([1, 1])}
        recovered = {"wave": np.array([1, -1])}
        self.assertAlmostEqual(waveform_mismatch(generator, detectors, injected, recovered), 2 / 3)
        opposite = {"wave": -injected["wave"]}
        self.assertAlmostEqual(waveform_mismatch(generator, detectors, injected, opposite), 2.0)

    def test_histogram_uses_importance_weights_and_forward_kl(self):
        reference = np.array([0.0, 1.0])
        weights = np.array([3.0, 1.0])
        overlap, kl = histogram_overlap_kl(reference, reference, weights, limits=(0, 1))
        self.assertAlmostEqual(overlap, 0.75)
        self.assertAlmostEqual(kl, 0.5 * np.log(4 / 3))

    def test_histogram_has_zero_overlap_for_disjoint_samples(self):
        overlap, kl = histogram_overlap_kl(
            np.array([0.0, 1.0]), np.array([4.0, 5.0]), np.ones(2), limits=(0, 5)
        )
        self.assertEqual(overlap, 0.0)
        self.assertEqual(kl, np.inf)

    def test_joint_estimator_retains_dependence_and_removes_redundant_time(self):
        rng = np.random.default_rng(42)
        time_a = rng.normal(size=256)
        delta_t = time_a + rng.normal(scale=0.1, size=256)
        reference = pd.DataFrame({
            "geocent_time_A": time_a,
            "geocent_time_B": time_a - delta_t,
            "delta_t_AB": delta_t,
        })
        model = reference.copy()
        model["delta_t_AB"] = rng.permutation(delta_t)
        model["geocent_time_B"] = time_a - model["delta_t_AB"]
        weights = np.ones(len(model))
        self.assertEqual(joint_overlap_kl(reference, reference, weights), (1.0, 0.0))
        overlap, kl = joint_overlap_kl(reference, model, weights)
        self.assertLess(overlap, 0.5)
        self.assertGreater(kl, 0.5)
