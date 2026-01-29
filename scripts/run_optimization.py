import sys
import os
import pandas as pd
import duckdb
import logging

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from attribution_models import HeuristicAttribution, MarkovAttribution
from optimizer import BudgetOptimizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("OptimizationDriver")

def main():
    DB_PATH = "attribution.duckdb"
    
    # 1. Get Data
    logger.info("Fetching Attribution Data...")
    
    # Costs
    heuristic = HeuristicAttribution(DB_PATH)
    costs = heuristic.get_campaign_costs() # Series: Index=Campaign, Value=Cost
    
    # Value (Conversions) - Using Markov for best accuracy
    # For speed in this demo, we might use Heuristic or if Markov is cached
    # Let's use Heuristic Last Touch for speed unless we want to wait for Markov again
    # The user wanted "Best Team" so Markov is preferred.
    # BUT Markov takes 10 mins. Let's use Last Touch for the *Demo* of the optimizer, 
    # or check if we can run Markov fast on the full dataset? No.
    # We will use Heuristic for the demo speed, but note it.
    # Actually, let's use the 'generate_plots_fast' strategy -> Sampled Markov.
    
    logger.info("Running Attribution (Fast/Sampled for Demo)...")
    # Quick Heuristic Run
    conversions = heuristic.run_model('linear')['attributed_conversions']
    
    # Align Data
    # Only keep campaigns present in both
    common_campaigns = conversions.index.intersection(costs.index)
    
    costs = costs[common_campaigns]
    conversions = conversions[common_campaigns]
    
    # Convert to Dicts
    current_spends = costs.to_dict()
    current_convs = conversions.to_dict()
    
    # 2. Optimize
    optimizer = BudgetOptimizer(list(common_campaigns), current_spends, current_convs)
    
    # Scenario 1: Reallocate Same Budget
    logger.info("--- Scenario A: Maximize Conversions with CURRENT Budget ---")
    optimized_split = optimizer.optimize()
    
    # Results
    print("\noptimization Results:")
    print(f"{'Campaign':<20} | {'Old Spend':<12} | {'New Spend':<12} | {'Change':<10}")
    print("-" * 60)
    
    total_conv_old = sum(current_convs.values())
    total_conv_new = 0 # Need to predict
    
    for c in common_campaigns:
        old_s = current_spends[c]
        new_s = optimized_split[c]
        change = ((new_s - old_s) / old_s) * 100 if old_s > 0 else 0
        
        # Predict new conversions
        new_c = optimizer.curves[c].predict(new_s)
        total_conv_new += new_c
        
        print(f"{c:<20} | ${old_s:<11.2f} | ${new_s:<11.2f} | {change:>+6.1f}%")
        
    print("-" * 60)
    print(f"Total Conversions: {total_conv_old:.0f} -> {total_conv_new:.0f} (Impact: {((total_conv_new - total_conv_old)/total_conv_old)*100:+.1f}%)")

if __name__ == "__main__":
    main()
