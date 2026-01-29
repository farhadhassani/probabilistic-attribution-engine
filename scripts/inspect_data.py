
import pandas as pd

try:
    print("Loading dataset from Hugging Face...")
    df = pd.read_csv("hf://datasets/criteo/criteo-attribution-dataset/criteo_attribution_dataset.tsv.gz", sep="\t")
    print("Dataset loaded successfully.")
    
    print("\n--- Shape ---")
    print(df.shape)
    
    print("\n--- Columns ---")
    print(df.columns.tolist())
    
    print("\n--- Info ---")
    print(df.info())
    
    print("\n--- Head ---")
    print(df.head())

    print("\n--- Describe ---")
    print(df.describe(include='all'))

except Exception as e:
    print(f"Error loading dataset: {e}")
