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
    LIMIT = 500_000 # Sample for speed
    
    print(f"Running Fast Mode (Limit {LIMIT} rows)...")
    
    # 1. Heuristic on Sample
    print("Running Heuristic Models...")
    # We can't easily limit inside the class without modifying it, 
    # BUT Heuristic SQL is fast anyway. The bottleneck is Markov on 16M rows.
    # Let's trust Heuristic will be fine, or modifying class might be needed.
    # Actually, let's subclass or monkeypatch for speed if needed, 
    # but DuckDB aggregates 16M rows in < 1s usually. 
    # The slow part was likely Python fetch of all paths for Markov.
    
    heuristic = HeuristicAttribution(DB_PATH) 
    lt = heuristic.run_model('last_touch')
    ft = heuristic.run_model('first_touch')
    
    # 2. Markov on Sample
    print("Training Markov Model (Sampled)...")
    markov = MarkovAttribution(DB_PATH)
    
    # Custom training query for sample
    # We overload the train method's query by manually executing it here and setting the matrix
    # Or better: Add a limit to the class? 
    # Let's iterate: The bottleneck is `df_transitions = self.con.execute(query).df()` on 16M rows -> huge DF.
    # We should run the aggregation in DuckDB and only fetch the small NxN matrix.
    # Wait, the current code DOES group by state/next_state. The result size is NxN (small).
    # Why is it slow? 
    # Ah, `STRING_AGG` in `_get_paths` was slow in the original `train`. 
    # But `train_rigorous` uses `LEAD` and `GROUP BY`. 
    # Maybe 16M window functions took time. 
    # Let's force a sample in the query.
    
    sample_query = """
        WITH SampledJourneys AS (
            SELECT journey_id FROM journeys LIMIT 100000 -- Sample journeys
        ),
        PathSteps AS (
            SELECT 
                j.journey_id,
                j.campaign as state,
                LEAD(j.campaign) OVER (PARTITION BY j.journey_id ORDER BY j.timestamp) as next_state,
                j.conversion
            FROM journeys j
            JOIN SampledJourneys s ON j.journey_id = s.journey_id
        )
        SELECT state, next_state, COUNT(*) as cnt
        FROM PathSteps
        WHERE next_state IS NOT NULL
        GROUP BY state, next_state
        
        UNION ALL
        -- End of path
        SELECT 
            campaign as state, 
            CASE WHEN conversion=1 THEN '(conv)' ELSE '(null)' END as next_state,
            COUNT(*) as cnt
        FROM (
            SELECT j.*, ROW_NUMBER() OVER (PARTITION BY j.journey_id ORDER BY j.timestamp DESC) as rn
            FROM journeys j
            JOIN SampledJourneys s ON j.journey_id = s.journey_id
        ) 
        WHERE rn=1
        GROUP BY 1, 2
        
        UNION ALL
        -- Start
        SELECT
            '(start)' as state,
            campaign as next_state,
            COUNT(*) as cnt
        FROM (
            SELECT j.*, ROW_NUMBER() OVER (PARTITION BY j.journey_id ORDER BY j.timestamp ASC) as rn
            FROM journeys j
            JOIN SampledJourneys s ON j.journey_id = s.journey_id
        )
        WHERE rn=1
        GROUP BY 1, 2
    """
    
    con = duckdb.connect(DB_PATH, read_only=True)
    df_transitions = con.execute(sample_query).df()
    
    # Manually build matrix
    from collections import defaultdict
    matrix = defaultdict(dict)
    for _, row in df_transitions.iterrows():
        matrix[row['state']][row['next_state']] = row['cnt']
        
    for state, trans in matrix.items():
        total = sum(trans.values())
        for next_state in trans:
            matrix[state][next_state] /= total
            
    markov.transition_matrix = matrix
    
    # Calculate Effects
    print("Calculating Removal Effects...")
    re = markov.calculate_removal_effects()
    
    total_conv = lt['attributed_conversions'].sum() # Use total from full heuristic (or sample? stick to full for scale)
    # Actually if Markov is sampled, the distribution is what matters.
    markov_res = markov.get_attributed_conversions(total_conv)
    mk = pd.Series(markov_res, name='attributed_conversions').to_frame()
    
    # Plotting
    print("Generating Plots...")
    
    # Comparison
    comparison = {
        'Last Touch': lt['attributed_conversions'],
        'First Touch': ft['attributed_conversions'],
        'Markov (Sampled)': mk['attributed_conversions']
    }
    plt_obj = plot_attribution_comparison(comparison)
    save_plot(plt_obj, 'attribution_comparison.png')
    
    # ROAS
    costs = heuristic.get_campaign_costs()
    plt_obj_roas = plot_roas_comparison(mk['attributed_conversions'], costs)
    save_plot(plt_obj_roas, 'roas_comparison.png')

    # Removal Effects
    plt_obj_re = plot_removal_effects(re)
    save_plot(plt_obj_re, 'removal_effects.png')
    
    print("Fast Generation Complete.")

if __name__ == "__main__":
    main()
