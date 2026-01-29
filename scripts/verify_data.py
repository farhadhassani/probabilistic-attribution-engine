import duckdb
import pandas as pd

DB_PATH = "attribution.duckdb"

def verify():
    print(f"Connecting to {DB_PATH}...")
    try:
        con = duckdb.connect(DB_PATH, read_only=True)
    except Exception as e:
        print(f"Could not connect: {e}")
        return

    print("\n--- Table Check: raw_impressions ---")
    try:
        count_raw = con.execute("SELECT COUNT(*) FROM raw_impressions").fetchone()[0]
        print(f"Row Count: {count_raw}")
        print("Schema:")
        print(con.execute("DESCRIBE raw_impressions").df())
    except Exception as e:
        print(f"Error checking raw_impressions: {e}")

    print("\n--- Table Check: journeys ---")
    try:
        count_journeys = con.execute("SELECT COUNT(*) FROM journeys").fetchone()[0]
        print(f"Row Count (Interactions): {count_journeys}")
        
        # Check sessions
        count_unique_journeys = con.execute("SELECT COUNT(DISTINCT journey_id) FROM journeys").fetchone()[0]
        print(f"Unique Journeys (Sessions): {count_unique_journeys}")
        
        print("Sample Data:")
        print(con.execute("SELECT * FROM journeys LIMIT 5").df())
        
    except Exception as e:
        print(f"Error checking journeys: {e}")

if __name__ == "__main__":
    verify()
