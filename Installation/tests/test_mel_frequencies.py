import sys
import unittest

import numpy as np

sys.path.insert(0, "./")
from nnAudio.librosa_functions import fft_frequencies, get_mel


class TestMelFrequencies(unittest.TestCase):
    def test_real_fft_bin_centers(self):
        for n_fft in (8, 9, 511, 512):
            with self.subTest(n_fft=n_fft):
                expected = np.arange(n_fft // 2 + 1) * (1800.0 / n_fft)
                np.testing.assert_allclose(fft_frequencies(1800, n_fft), expected)

    def test_odd_final_bin_contributes_to_last_filter(self):
        # Below 1 kHz the default mel scale is linear. The last triangle
        # peaks at 600 Hz and falls to zero at 900 Hz. Bin 4 is at 800 Hz.
        weights = get_mel(sr=1800, n_fft=9, n_mels=2, norm=None)
        np.testing.assert_allclose(weights[:, -1], [0.0, 1.0 / 3.0])
