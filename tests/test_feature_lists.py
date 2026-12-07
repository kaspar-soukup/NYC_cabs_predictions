import unittest

from src.features.feature_lists import COMMON_FEATURES, YELLOW_HISTORY, RIDEHAIL_HISTORY, COMBINED_FEATURES


class FeatureListsTest(unittest.TestCase):
    def test_service_isolation(self):
        for service, other in ((YELLOW_HISTORY, "fhvhv"), (RIDEHAIL_HISTORY, "yellow")):
            self.assertFalse(any(other in name or "combined" in name for name in COMMON_FEATURES + service))
        self.assertFalse(set(YELLOW_HISTORY) & set(RIDEHAIL_HISTORY))
        self.assertFalse({"actual", "pickups", "dropoffs"} & set(COMMON_FEATURES + YELLOW_HISTORY + RIDEHAIL_HISTORY + COMBINED_FEATURES))


if __name__ == "__main__":
    unittest.main()
