import unittest
import numpy as np
import torch

from tiny_voca_uz.buzz import buzz_metrics, frame_owners
from tiny_voca_uz.model import pulse_train

RATE, HOP = 24000, 256


class BuzzTests(unittest.TestCase):
    def setUp(self):
        self.noise = 0.1 * np.random.default_rng(0).standard_normal(100 * HOP)
        self.pulses = 0.1 * pulse_train(torch.full((1, 100), 130.0), RATE, HOP)[0].numpy()

    def test_pulse_train_in_a_voiceless_consonant_is_buzz(self):
        noise = buzz_metrics(self.noise, ("s",), (100,), RATE, HOP, {"æ"})
        buzz = buzz_metrics(self.pulses, ("s",), (100,), RATE, HOP, {"æ"})
        self.assertGreater(buzz["unvoiced_periodicity"], 0.9)
        self.assertLess(noise["unvoiced_periodicity"], 0.5)
        self.assertIsNone(noise["vowel_hf_flatness"])           # no vowel frames: no number, not zero

    def test_a_purely_harmonic_upper_band_is_flagged(self):
        harmonic = buzz_metrics(self.pulses, ("æ",), (100,), RATE, HOP, {"æ"})
        noisy = buzz_metrics(self.noise, ("æ",), (100,), RATE, HOP, {"æ"})
        self.assertLess(harmonic["vowel_hf_flatness"], noisy["vowel_hf_flatness"] / 3)
        self.assertGreater(harmonic["vowel_hf_cpp"], noisy["vowel_hf_cpp"] + 2)

    def test_frames_follow_durations_and_skip_pauses(self):
        self.assertEqual(frame_owners(("<bos>", "s", "<sp>", "æ"), (2, 1, 0, 3)), ["<bos>", "<bos>", "s", "æ", "æ", "æ"])
        result = buzz_metrics(self.noise[:6 * HOP], ("<bos>", "s", "<sp>", "æ"), (2, 1, 0, 3), RATE, HOP, {"æ"})
        self.assertEqual((result["unvoiced_frames"], result["vowel_frames"]), (1, 3))


if __name__ == "__main__":
    unittest.main()
