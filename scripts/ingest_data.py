import duckdb
import pandas as pd
import time
import os

DB_PATH = "attribution.duckdb"
DATASET_URL = "hf://datasets/criteo/criteo-attribution-dataset/criteo_attribution_dataset.tsv.gz"
CHUNK_SIZE = 100_000

def ingest_data():
    print(f"Connecting to DuckDB: {DB_PATH}...")
    con = duckdb.connect(DB_PATH)
    
    # 1. Create Raw Table
    print("Creating raw table schema...")
    con.execute("DROP TABLE IF EXISTS raw_impressions")
    con.execute("""
        CREATE TABLE raw_impressions (
            timestamp BIGINT,
            uid STRING,
            campaign STRING,
            conversion INTEGER,
            conversion_timestamp BIGINT,
            conversion_id BIGINT,
            attribution INTEGER,
            click INTEGER,
            click_pos INTEGER,
            click_nb INTEGER,
            cost DOUBLE,
            cpo DOUBLE,
            time_since_last_click DOUBLE,
            cat1 STRING, cat2 STRING, cat3 STRING, cat4 STRING, cat5 STRING, 
            cat6 STRING, cat7 STRING, cat8 STRING, cat9 STRING
        )
    """)
    
    # 2. Load Data in Chunks
    print(f"Streaming data from {DATASET_URL}...")
    try:
        # Using pandas to handle the compression and streaming safely
        with pd.read_csv(DATASET_URL, sep='\t', chunksize=CHUNK_SIZE) as reader:
            for i, chunk in enumerate(reader):
                # Optimize types if needed, but DuckDB handles pandas dfs natively
                con.execute("INSERT INTO raw_impressions SELECT * FROM chunk")
                if i % 10 == 0:
                    print(f"Processed {i * CHUNK_SIZE} rows...")
                    
        print("Raw data ingestion complete.")
        
    except Exception as e:
        print(f"Error during ingestion: {e}")
        return

    # 3. Sessionization logic (The "Expert" Upgrade)
    # Definition: A session (journey) ends if there is a conversion OR if there is a 30-day gap (approx 2.59e6 seconds)
    # We will construct a journey_id based on this.
    
    print("Creating optimized indices...")
    con.execute("CREATE INDEX idx_uid_ts ON raw_impressions(uid, timestamp)")
    
    print("Calculating Sessions/Journeys...")
    con.execute("DROP TABLE IF EXISTS journeys")
    
    # We'll use a rigorous SQL approach:
    # 1. Identify "New Session Start" events (lag > 30 days OR previous was conversion)
    # 2. Cumulative Sum to assign session IDs
    
    con.execute("""
        CREATE TABLE journeys AS
        WITH Lagged AS (
            SELECT 
                *,
                LAG(timestamp) OVER (PARTITION BY uid ORDER BY timestamp) as prev_ts,
                LAG(conversion) OVER (PARTITION BY uid ORDER BY timestamp) as prev_conv
            FROM raw_impressions
        ),
        SessionFlags AS (
            SELECT 
                *,
                CASE 
                    WHEN prev_ts IS NULL THEN 1 
                    WHEN (timestamp - prev_ts) > (30 * 24 * 60 * 60) THEN 1 -- 30 days gap
                    WHEN prev_conv = 1 THEN 1 -- Previous event was a conversion, start new journey
                    ELSE 0 
                END as is_new_session
            FROM Lagged
        ),
        Sessionized AS (
            SELECT
                *,
                SUM(is_new_session) OVER (PARTITION BY uid ORDER BY timestamp ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) as user_session_seq
            FROM SessionFlags
        )
        SELECT 
            uid || '_' || CAST(user_session_seq AS STRING) as journey_id,
            *
        FROM Sessionized
    """)
    
    row_count = con.execute("SELECT COUNT(*) FROM journeys").fetchone()[0]
    print(f"Sessionization complete. Created table 'journeys' with {row_count} weighted interactions.")
    
    # 4. Cleanup
    # con.execute("DROP TABLE raw_impressions") # Optional: Keep for debugging for now
    
    con.close()
    print("Ingestion Data Pipeline Finished.")

if __name__ == "__main__":
    if os.path.exists(DB_PATH):
        # For this demo, let's remove it to ensure fresh run if user asks
        print("Removing existing DB for fresh start...")
        os.remove(DB_PATH)
        
    ingest_data()
