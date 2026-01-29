import unittest
import sys
import os
import numpy as np
import pandas as pd
from collections import defaultdict

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from attribution_models import MarkovAttribution
from optimizer import BudgetOptimizer

class TestPhase2(unittest.TestCase):
    def test_optimizer(self):
        # Dummy data
        channels = ['A', 'B']
        current_spends = {'A': 1000, 'B': 1000}
        current_convs = {'A': 100, 'B': 50} # A is more efficient
        
        opt = BudgetOptimizer(channels, current_spends, current_convs)
        
        # Optimize with same total budget (2000)
        res = opt.optimize(new_budget=2000)
        
        print("\nOptimizer Test Result:", res)
        # Expect A to get more budget than B
        self.assertTrue(res['A'] > res['B'])
        self.assertAlmostEqual(res['A'] + res['B'], 2000, places=2)

    def test_bootstrapping(self):
        # Mock Markov Model
        model = MarkovAttribution(":memory:", read_only=False)
        
        # Manually inject matrix and counts
        # Start -> A (10), Start -> B (10)
        # A -> Conv (9), A -> Null (1) -> High conversion
        # B -> Conv (1), B -> Null (9) -> Low conversion
        
        model.transition_matrix = {
            '(start)': {'A': 0.5, 'B': 0.5},
            'A': {'(conv)': 0.9, '(null)': 0.1},
            'B': {'(conv)': 0.1, '(null)': 0.9}
        }
        
        model.transition_counts = {
            '(start)': {'A': 10, 'B': 10},
            'A': {'(conv)': 9, '(null)': 1},
            'B': {'(conv)': 1, '(null)': 9}
        }
        
        # Run Calculation
        # Bootstrap should show A has higher importance than B with some variance
        df_ci = model.calculate_confidence_intervals(iterations=10)
        
        print("\nConfidence Intervals:\n", df_ci)
        
        # Check structure
        self.assertIn('mean', df_ci.columns)
        self.assertIn('lower_ci', df_ci.columns)
        self.assertIn('A', df_ci.index)
        
        # A should have higher mean removal effect than B
        self.assertTrue(df_ci.loc['A', 'mean'] > df_ci.loc['B', 'mean'])

if __name__ == '__main__':
    unittest.main()
