import math
import unittest
from extra_model import iris


class AssignmentTests(unittest.TestCase):
    def test_iris(self):
        for x, label in [([5.1,3.5,1.4,.2], 'setosa'), ([6.4,3.2,4.5,1.5], 'versicolor'),
                         ([6.3,3.3,6,2.5], 'virginica')]:
            scores = iris.predict(x)
            self.assertAlmostEqual(sum(scores.values()), 1)
            self.assertEqual(max(scores, key=scores.get), label)
        with self.assertRaises(ValueError):
            iris.predict([1,2,3,math.nan])

    def test_tabular_transform(self):
        import inference as ml
        import joblib
        import pandas as pd
        fields = ml.metadata('tabular')['fields']
        row = {f['name']: f['default'] for f in fields}
        prep = joblib.load(ml.ROOT / 'preprocessor.pkl')
        self.assertEqual(prep.transform(pd.DataFrame([row])).shape, (1,98))
