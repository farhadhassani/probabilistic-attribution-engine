# Multi-Touch Attribution Modeling for Campaigns
**Author:** Farhad Hassani  
**Email:** farhadh202@gmail.com  
**Portfolio:** [GitHub Profile](https://github.com/farhadh202)

## 🚀 Project Overview
This project builds a sophisticated **Multi-Touch Attribution (MTA)** system to assign credit to marketing touchpoints and optimize ad spend. Moving beyond simple "Last Click" metrics, we implement **Probabilistic Markov Chain Modeling** to understand the true causal impact of each channel.

This project was refined by a virtual expert team to meet enterprise data science standards.

## 🏆 Key Improvements & Upgrades
*   **From SQLite to DuckDB**: Switched to an OLAP database to handle 16M+ rows with sub-second query latency.
*   **Sessionization Engine**: Replaced simple "User-Level" aggregation with "Journey-Level" sessionization using SQL Window Functions (30-day inactivity logic).
*   **Causal Modeling**: Moved from Heuristic (Rule-based) to Probabilistic (Markov Chains) to measure the *removal effect* of ads.
*   **Financial Rigor**: Added ROAS (Revenue/Cost) and CPA optimization to link model outputs to business value.

## 🔑 Key Features
*   **High-Performance Data Engine**: Uses **DuckDB** for blazing-fast analytics on the 16M+ row Criteo dataset.
*   **Rigorous Sessionization**: Implements complex SQL window functions to identifying user journeys based on 30-day inactivity windows.
*   **Advanced Modeling**:
    *   **Heuristic**: First-Touch, Last-Touch, Linear.
    *   **Probabilistic**: Markov Chain simulation (Removal Effects).
*   **Financial Impact**: Calculates **ROAS** (Return on Ad Spend) and **CPA** (Cost Per Acquisition) to guide budget decisions.
*   **Budget Optimization**: Simulation engine to recommend budget shifts.

## 🛠️ Architecture
*   **`d:/Antigraph/.../scripts/ingest_data.py`**: ETL pipeline. Downloads Criteo data, loads into DuckDB, and performs sessionization.
*   **`d:/Antigraph/.../src/attribution_models.py`**: Core Python library containing `HeuristicAttribution` and `MarkovAttribution` classes.
*   **`d:/Antigraph/.../notebooks/run_attribution.ipynb`**: Main driver notebook for running models and vizualizations.
*   **`d:/Antigraph/.../notebooks/eda_analysis.ipynb`**: Exploratory Data Analysis.

## 📦 Installation & Usage

1.  **Install Dependencies**:
    ```bash
    pip install duckdb pandas numpy matplotlib seaborn ipykernel
    ```

2.  **Ingest Data**:
    *   This downloads the dataset from Hugging Face and builds the local `attribution.duckdb` database.
    ```bash
    python scripts/ingest_data.py
    ```

3.  **Run Tests**:
    *   Verify the logic of the attribution models using the built-in test suite.
    *   **Test Case**: Checks if `MarkovAttribution` correctly calculates transition probabilities on a toy dataset (`Start -> A -> B -> Conv`).
    ```bash
    python -m unittest tests/test_attribution.py
    ```

3.  **Run Analysis**:
    *   Open `notebooks/run_attribution.ipynb` in Jupyter/VSCode.
    *   Execute cells to see the comparison between Last Touch and Markov models.

## 📊 Methodology
### Data Processing
We define a "Journey" as a sequence of interactions by a user `uid` with no gap larger than 30 days. If a conversion occurs, the journey ends.

### Markov Model
We treat user journeys as chains of events (e.g., `Start -> FB -> Email -> Display -> Conversion`). The model calculates the probability of transition between states. The **Removal Effect** measures how much the probability of conversion drops if a specific channel is removed, serving as a proxy for causal weight.

## 📊 Visuals & Outputs
The system generates professional-grade visualizations to interpret the complex model results:

### 1. Attribution Comparison
*How does credit shift when we use a sophisticated model?*
![Attribution Comparison](docs/images/attribution_comparison.png)

### 2. ROAS Analysis (Financial Impact)
*Which channels are actually efficient?*
![ROAS Analysis](docs/images/roas_comparison.png)

### 3. Removal Strategy
*What happens if we stop spending on a channel?*
![Removal Effects](docs/images/removal_effects.png)

## 📈 Future Improvements
*   Implement Shapley Value (Game Theory) attribution (computationally intensive).
*   Add time-decay weighting to heuristic models.

## 📞 Contact
For any inquiries about the implementation of the Markov Chain models or DuckDB optimization:
**Farhad Hassani**  
farhadh202@gmail.com
