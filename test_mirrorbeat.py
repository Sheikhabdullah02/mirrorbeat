import unittest
from unittest.mock import patch

import mirrorbeat as m


class Mirrorbeat(unittest.TestCase):
    def test_the_file_holds_302_different_patients(self):
        self.assertEqual((len(m.full), len(m.unique)), (1025, 302))
        self.assertFalse(m.unique.duplicated().any())

    def test_copies_inflate_a_model_that_memorises(self):
        # Two quick models are enough; the random forest would make this slow.
        quick = {name: m.models[name] for name in ("Nearest neighbour", "Logistic regression")}
        with patch.object(m, "models", quick):
            copies, once = m.scores(m.full), m.scores(m.unique)
        self.assertGreater(copies["Nearest neighbour"], 98)
        self.assertLess(once["Nearest neighbour"], 80)
        self.assertLess(copies["Logistic regression"] - once["Logistic regression"], 5)

    def test_the_answer_is_not_among_the_inputs(self):
        # Random labels must score like a coin toss. A leak of the target would score near 100%.
        shuffled = m.unique.assign(target=m.unique["target"].sample(frac=1, random_state=0).to_numpy())
        with patch.object(m, "models", {"Logistic regression": m.models["Logistic regression"]}):
            self.assertLess(m.scores(shuffled)["Logistic regression"], 62)


if __name__ == "__main__":
    unittest.main()
