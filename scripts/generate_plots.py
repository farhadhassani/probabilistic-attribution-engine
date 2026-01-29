import sys
import os
import matplotlib.pyplot as plt
import pandas as pd
import duckdb

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from attribution_models import HeuristicAttribution, MarkovAttribution
from visualize_results import plot_attribution_comparison, plot_roas_comparison, plot_removal_effects

# Override verify/show to save instead
def save_plot(plt_obj, filename):
    output_dir = os.path.join(os.path.dirname(__file__), '../docs/images')
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    plt_obj.savefig(path)
    plt_obj.close()
    print(f"Saved {path}")

def main():
    DB_PATH = "attribution.duckdb"
    
    print("Running Heuristic Models...")
    heuristic = HeuristicAttribution(DB_PATH, read_only=True)
    lt = heuristic.run_model('last_touch')
    ft = heuristic.run_model('first_touch')
    
    print("Training Markov Model...")
    markov = MarkovAttribution(DB_PATH, read_only=True)
    markov.train_rigorous()
    re = markov.calculate_removal_effects()
    
    total_conv = lt['attributed_conversions'].sum()
    markov_res = markov.get_attributed_conversions(total_conv)
    mk = pd.Series(markov_res, name='attributed_conversions').to_frame()
    
    # Plot 1: Attribution Comparison
    print("Generating Attribution Comparison Plot...")
    df = pd.DataFrame({
        'Last Touch': lt['attributed_conversions'],
        'First Touch': ft['attributed_conversions'],
        'Markov': mk['attributed_conversions']
    })
    # Filter top 10
    df['total'] = df.sum(axis=1)
    df = df.sort_values('total', ascending=False).head(10).drop('total', axis=1)
    
    df.plot(kind='bar', figsize=(14, 7), width=0.8) # This line was using pandas plot, need to switch to our function
    # Wait, our function plot_attribution_comparison accepts dict.
    # Let's use the function directly.
    plt_obj = plot_attribution_comparison(comparison)
    save_plot(plt_obj, 'attribution_comparison.png')
    
    # Plot 2: ROAS
    print("Generating ROAS Plot...")
    costs = heuristic.get_campaign_costs()
    plt_obj_roas = plot_roas_comparison(mk['attributed_conversions'], costs)
    save_plot(plt_obj_roas, 'roas_comparison.png')

    # Plot 3: Removal Effects (New)
    print("Generating Removal Effects Plot...")
    plt_obj_re = plot_removal_effects(re)
    save_plot(plt_obj_re, 'removal_effects.png')

if __name__ == "__main__":
    main()
