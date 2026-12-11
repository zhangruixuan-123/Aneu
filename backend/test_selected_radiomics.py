import unittest
from selected_radiomics import execute_selected


class FakeExtractor:
    def __init__(self):
        self.enabledFeatures = {"glcm": [], "shape": []}
        self.enabledImagetypes = {"Wavelet": {}, "LoG": {"sigma": [1, 2, 3]}, "LBP3D": {},
                                  "Original": {}, "Square": {}}
        self.calls = []

    def computeFeatures(self, image, mask, filtered, **kwargs):
        self.calls.append((filtered, dict(self.enabledFeatures)))
        return {f"{filtered}_{cls}_{n}": 7
                for cls, names in self.enabledFeatures.items() for n in names}

    def execute(self, image, mask, label):
        result = {f"original_{cls}_{n}": 3 for cls, names in self.enabledFeatures.items() for n in names}
        branches = {"Wavelet": ["wavelet-LLH", "wavelet-LLL"],
                    "LoG": ["log-sigma-1-0-mm-3D", "log-sigma-2-0-mm-3D"],
                    "LBP3D": ["lbp-3D-k", "lbp-3D-m1", "lbp-3D-m2"],
                    "Original": ["original"]}
        for kind, _ in self.enabledImagetypes.items():
            for filtered in branches[kind]:
                result.update(self.computeFeatures(image, mask, filtered))
        return result


class ModelSelectedTest(unittest.TestCase):
    def test_filter_class_feature_allowlist(self):
        x = FakeExtractor()
        names = {"original_shape_Elongation", "wavelet_LLH_glcm_Idn",
                 "log_sigma_2_0_mm_3D_firstorder_Maximum", "lbp_3D_k_glrlm_RunVariance"}
        actual = execute_selected(x, None, None, 1, names)
        self.assertEqual(set(actual), names)
        self.assertEqual(x.calls, [("wavelet-LLH", {"glcm": ["Idn"]}),
                                   ("log-sigma-2-0-mm-3D", {"firstorder": ["Maximum"]}),
                                   ("lbp-3D-k", {"glrlm": ["RunVariance"]})])
        self.assertEqual(x.enabledImagetypes["LoG"]["sigma"], [1, 2, 3])
        self.assertIn("Square", x.enabledImagetypes)

    def test_shape2d_name(self):
        x = FakeExtractor()
        self.assertEqual(execute_selected(x, None, None, 2, {"Sphericity"}, {"Sphericity"}),
                         {"Sphericity": 3.0})
        self.assertEqual(x.calls, [])

    def test_generated_feature_is_required(self):
        with self.assertRaisesRegex(ValueError, 'Missing required'):
            execute_selected(FakeExtractor(), None, None, 1, {"wavelet_HHH_glcm_Idn"})


if __name__ == "__main__":
    unittest.main()
