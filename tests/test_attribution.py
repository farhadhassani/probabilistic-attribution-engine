import unittest
import pandas as pd
import duckdb
import sys
import os
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from attribution_models import MarkovAttribution

class TestMarkovAttribution(unittest.TestCase):
    def setUp(self):
        # Create in-memory DuckDB for testing
        self.db_path = ":memory:"
        self.model = MarkovAttribution(self.db_path, read_only=False)
        
        # Setup Toy Data
        # Path 1: Start -> A -> B -> Conv (1 instance)
        # Path 2: Start -> A -> Conv (1 instance)
        # Path 3: Start -> B -> Null (1 instance - non-conversion)
        
        self.model.con.execute("CREATE TABLE journeys (journey_id STRING, campaign STRING, timestamp BIGINT, conversion INTEGER, is_new_session INTEGER DEFAULT 1)")
        
        # Journey 1: A -> B -> Conv
        self.model.con.execute("INSERT INTO journeys VALUES ('j1', 'A', 1, 0, 1)")
        self.model.con.execute("INSERT INTO journeys VALUES ('j1', 'B', 2, 1, 0)") # Conversion happens at B event? Or separate row?
        # In our schema, conversion is a flag on the impression row. 
        # If 'B' led to conversion, conversion=1 on that row.
        
        # Journey 2: A -> Conv
        self.model.con.execute("INSERT INTO journeys VALUES ('j2', 'A', 3, 1, 1)")
        
        # Journey 3: B -> Null
        self.model.con.execute("INSERT INTO journeys VALUES ('j3', 'B', 4, 0, 1)")

    def test_transition_matrix(self):
        # Determine logical transitions
        # J1: Start->A, A->B, B->(conv)
        # J2: Start->A, A->(conv)
        # J3: Start->B, B->(null)
        
        # Transitions count:
        # Start->A: 2 (J1, J2)
        # Start->B: 1 (J3)
        # A->B: 1 (J1)
        # A->(conv): 1 (J2)
        # B->(conv): 1 (J1)
        # B->(null): 1 (J3)
        
        matrix = self.model.train_rigorous()
        
        # Verify specific probabilities
        # P(Start -> A) = 2/3
        self.assertAlmostEqual(matrix['(start)']['A'], 2/3)
        # P(A -> B) = 0.5 (1 out of 2, A->B vs A->Conv)
        self.assertAlmostEqual(matrix['A']['B'], 0.5)
        
    def test_removal_effect(self):
        # If we remove A:
        # J1 becomes Start -> (null) (blocked)
        # J2 becomes Start -> (null)
        # J3 remains Start -> B -> (null)
        # Conversions drop from 2 to 0. Removal effect should be 1.0?
        # Let's see what the calc returns.
        
        self.model.train_rigorous()
        effects = self.model.calculate_removal_effects()
        
        # Effect of A should be high
        print("Removal Effects:", effects)
        self.assertTrue(effects['A'] > 0.5)

if __name__ == '__main__':
    unittest.main()
