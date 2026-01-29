import unittest
import sys
import os
import duckdb

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from attribution_models import TimeDecayAttribution, ShapleyAttribution

class TestPhase3(unittest.TestCase):
    def setUp(self):
        self.db = ":memory:"
        self.con = duckdb.connect(self.db)
        self.con.execute("CREATE TABLE journeys (journey_id STRING, campaign STRING, timestamp BIGINT, conversion INTEGER, is_new_session INTEGER DEFAULT 1)")
        # Setup Data
        # J1: A (Day 1) -> B (Day 7) -> Conv (Day 7). End TS = Day 7.
        # A is 6 days ago. B is 0 days ago.
        # Weights: B=1.0, A=2^(-6/7) ~= 0.55
        self.con.execute("INSERT INTO journeys VALUES ('j1', 'A', 0, 0, 1)") # Day 0
        self.con.execute("INSERT INTO journeys VALUES ('j1', 'B', 518400, 1, 0)") # Day 6 (6*24*3600)

    def test_time_decay(self):
        model = TimeDecayAttribution(self.db, read_only=False)
        # Use existing connection trick or passing read_only=False to use the file?
        # Actually AttributionModel opens its own connection. 
        # For :memory:, we need to share connection or re-create data in the model's connection.
        # The class design opens a NEW connection. :memory: is not shared.
        
        # Override connection for test
        model.con = self.con 
        
        res = model.run_model(half_life_days=6.0)
        print("Time Decay Res:\n", res)
        
        # A (Day 0) vs End (Day 6). Diff = 6 days. Half life = 6.
        # Weight A = 2^(-1) = 0.5
        # B (Day 6) vs End (Day 6). Diff = 0.
        # Weight B = 1.0
        # Total Weight = 1.5. 
        # Attributed A = 0.5 / 1.5 = 0.33
        # Attributed B = 1.0 / 1.5 = 0.66
        
        self.assertAlmostEqual(res.loc['A']['attributed_conversions'], 1/3, places=2)
        self.assertAlmostEqual(res.loc['B']['attributed_conversions'], 2/3, places=2)

    def test_simple_shapley(self):
        model = ShapleyAttribution(self.db, read_only=False)
        model.con = self.con
        
        res = model.run_simple_shapley()
        print("Shapley Res:\n", res)
        
        # J1 has A and B (Unique). 2 channels.
        # Credit A = 0.5, Credit B = 0.5
        self.assertAlmostEqual(res.loc['A']['attributed_conversions'], 0.5)
        self.assertAlmostEqual(res.loc['B']['attributed_conversions'], 0.5)

if __name__ == '__main__':
    unittest.main()
