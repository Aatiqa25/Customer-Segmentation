# Customer Segmentation Project

A complete customer segmentation analysis using the Mall Customers dataset with both K-Means and DBSCAN clustering algorithms.

## Live demo
Try the demo here:

[Open the live demo → Customer Segmentation Project by Aatiqa](http://customer-segmentation-by-nastenka.streamlit.app/)

## Project Structure

```
/project
  ├─ customer_segmentation.ipynb    # Complete analysis notebook
  ├─ app.py                        # Interactive Streamlit GUI
  ├─ data/
  │    └─ Mall_Customers.csv       # Dataset file
  ├─ outputs/                      # Generated results
  ├─ requirements.txt              # Python dependencies
  └─ README.md                     # This file
```

## Features

### Jupyter Notebook (`customer_segmentation.ipynb`)
- Complete step-by-step analysis with numbered sections
- K-Means clustering with elbow method and silhouette analysis
- DBSCAN clustering with parameter optimization
- Comprehensive visualizations and cluster profiling
- Comparison between clustering algorithms
- Automated data export

### Streamlit GUI (`app.py`)
- Interactive web interface for clustering analysis
- File upload functionality for custom datasets
- Real-time parameter adjustment
- Algorithm comparison (K-Means vs DBSCAN)
- Automatic optimal parameter selection
- Results visualization and CSV download

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Place the Mall_Customers.csv file in the `data/` directory, or upload it through the web interface.

## Usage

### Running the Jupyter Notebook

1. Start Jupyter:
```bash
jupyter notebook
```

2. Open `customer_segmentation.ipynb` and run all cells from top to bottom.

### Running the Streamlit App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## Dataset

The project uses the Mall Customers dataset with the following expected columns:
- Gender
- Age  
- Annual Income (k$)
- Spending Score (1-100)

If your dataset has different column names, the application will automatically detect and allow you to map the appropriate columns.

## Algorithms

### K-Means Clustering
- Optimal k selection using silhouette analysis
- Elbow method for validation
- Cluster centroid visualization
- Customer segment profiling

### DBSCAN Clustering
- Automatic eps parameter suggestion using k-distance plot
- Noise point identification
- Irregular cluster shape detection
- Outlier analysis

## Output

- Clustered customer data saved to `outputs/clustered_customers.csv`
- Comprehensive visualizations and statistical analysis
- Business-ready customer segment profiles
- Downloadable results through the web interface

## Technical Details

- **Language**: Python 3.7+
- **Libraries**: Pandas, NumPy, Matplotlib, Scikit-learn, Streamlit
- **Random State**: 42 (for reproducibility)
- **Scaling**: StandardScaler for feature normalization
- **Visualization**: Clean, professional plots with proper labeling

## Creator

Created by Aatiqa Sadiq for Elevvo Pathways
