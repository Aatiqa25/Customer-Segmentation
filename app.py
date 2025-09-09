import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
import os
import io

st.set_page_config(page_title="Customer Segmentation", layout="wide")

st.markdown("""
<style>
    /* Hide default Streamlit header */
    .stApp > header {
        background-color: transparent;
    }
    
    /* Main banner styling */
    .main-banner {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 40px 30px;
        border-radius: 15px;
        margin: -20px -20px 30px -20px;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        animation: slideInFromTop 1.2s ease-out;
        position: relative;
        overflow: hidden;
    }
    
    .main-banner::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.1), transparent);
        animation: shimmer 3s infinite;
    }
    
    .main-banner h1 {
        color: white;
        font-size: 3.2em;
        font-weight: 700;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        animation: fadeInScale 1.5s ease-out 0.3s both;
    }
    
    .main-banner .subtitle {
        color: rgba(255,255,255,0.9);
        font-size: 1.3em;
        margin: 15px 0;
        font-weight: 400;
        animation: fadeInScale 1.5s ease-out 0.6s both;
    }
    
    .main-banner .company {
        color: #ffd700;
        font-size: 1.1em;
        font-weight: 600;
        margin-top: 10px;
        animation: fadeInScale 1.5s ease-out 0.9s both;
    }
    
    /* Creator banner styling */
    .creator-banner {
        position: fixed !important;
        bottom: 20px !important;
        right: 20px !important;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        padding: 15px 25px !important;
        border-radius: 30px !important;
        font-size: 14px !important;
        font-weight: 600 !important;
        box-shadow: 0 8px 25px rgba(0,0,0,0.3) !important;
        z-index: 999999 !important;
        opacity: 0 !important;
        animation: fadeInFloat 2s ease-in-out 1s forwards !important;
        backdrop-filter: blur(10px) !important;
        border: 1px solid rgba(255,255,255,0.2) !important;
        pointer-events: auto !important;
        width: auto !important;
        height: auto !important;
        display: block !important;
    }
    
    .creator-banner:hover {
        opacity: 1 !important;
        transform: translateY(-3px) scale(1.05);
        transition: all 0.4s ease;
        box-shadow: 0 12px 35px rgba(0,0,0,0.3);
    }
    
    .floating {
        animation: floating 4s ease-in-out infinite;
    }
    
    /* Professional section headers */
    .section-header {
        background: linear-gradient(90deg, #f8f9fa 0%, #e9ecef 100%);
        padding: 15px 20px;
        border-radius: 10px;
        border-left: 5px solid #2a5298;
        margin: 30px 0 20px 0;
        font-weight: 600;
        color: #2c3e50;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
    }
    
    /* Comparison section styling */
    .comparison-container {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 25px;
        border-radius: 15px;
        margin: 20px 0;
        box-shadow: 0 5px 20px rgba(0,0,0,0.1);
        border: 1px solid rgba(255,255,255,0.2);
    }
    
    .algorithm-card {
        background: white;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        margin: 10px 0;
        border-left: 4px solid #2a5298;
        transition: transform 0.3s ease;
    }
    
    .algorithm-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0,0,0,0.12);
    }
    
    /* Animations */
    @keyframes slideInFromTop {
        0% {
            opacity: 0;
            transform: translateY(-50px);
        }
        100% {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    @keyframes fadeInScale {
        0% {
            opacity: 0;
            transform: scale(0.8);
        }
        100% {
            opacity: 1;
            transform: scale(1);
        }
    }
    
    @keyframes fadeInFloat {
        0% {
            opacity: 0;
            transform: translateY(30px) scale(0.8);
        }
        100% {
            opacity: 0.85;
            transform: translateY(0px) scale(1);
        }
    }
    
    @keyframes floating {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-8px); }
    }
    
    @keyframes shimmer {
        0% { left: -100%; }
        100% { left: 100%; }
    }
    
    /* Hide Streamlit branding */
    .css-1d391kg {
        display: none;
    }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>

<div class="main-banner">
    <h1>Customer Segmentation</h1>
    <div class="subtitle">Advanced clustering analysis using K-Means and DBSCAN algorithms</div>
    <div class="company">Elevvo Pathways</div>
</div>
""", unsafe_allow_html=True)

@st.cache_data
def load_sample_data():
    try:
        df = pd.read_csv('data/Mall_Customers.csv')
        return df
    except FileNotFoundError:
        return None

@st.cache_data
def perform_clustering(data, features, algorithm, **params):
    X = data[features].copy()
    
    if params.get('scaling', True):
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = X.values
        scaler = None
    
    if algorithm == "K-Means":
        k = params.get('k', 3)
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X_scaled)
        centroids = model.cluster_centers_
        if scaler:
            centroids_original = scaler.inverse_transform(centroids)
        else:
            centroids_original = centroids
        return labels, X_scaled, scaler, model, centroids_original
    
    elif algorithm == "DBSCAN":
        eps = params.get('eps', 0.5)
        min_samples = params.get('min_samples', 5)
        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(X_scaled)
        return labels, X_scaled, scaler, model, None

@st.cache_data
def calculate_silhouette_scores(data, features, scaling=True):
    X = data[features].copy()
    
    if scaling:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = X.values
    
    k_range = range(2, 11)
    scores = []
    inertias = []
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        scores.append(score)
        inertias.append(kmeans.inertia_)
    
    return k_range, scores, inertias

@st.cache_data
def suggest_dbscan_eps(data, features, min_samples, scaling=True):
    X = data[features].copy()
    
    if scaling:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = X.values
    
    neighbors = NearestNeighbors(n_neighbors=min_samples)
    neighbors_fit = neighbors.fit(X_scaled)
    distances, indices = neighbors_fit.kneighbors(X_scaled)
    distances = np.sort(distances[:, min_samples-1], axis=0)
    
    suggested_eps = np.percentile(distances, 90)
    return distances, suggested_eps

with st.sidebar:
    st.markdown('<div class="section-header">Configuration Panel</div>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Upload Mall_Customers.csv", type=['csv'])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success("File uploaded successfully!")
    else:
        df = load_sample_data()
        if df is not None:
            st.info("Using sample data from data/Mall_Customers.csv")
        else:
            st.warning("Please upload Mall_Customers.csv or place it in data/ folder")
    
    if df is not None:
        st.markdown('<div class="section-header">Feature Selection</div>', unsafe_allow_html=True)
        
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        income_options = [col for col in df.columns if 'income' in col.lower() or 'Income' in col]
        spending_options = [col for col in df.columns if 'spending' in col.lower() or 'Spending' in col or 'score' in col.lower() or 'Score' in col]
        
        income_col = st.selectbox("Income Column", 
                                income_options if income_options else numeric_columns,
                                index=0 if income_options else 0)
        
        spending_col = st.selectbox("Spending Score Column", 
                                  spending_options if spending_options else numeric_columns,
                                  index=0 if spending_options else (1 if len(numeric_columns) > 1 else 0))
        
        include_age = st.checkbox("Include Age in clustering", value=False)
        
        features = [income_col, spending_col]
        if include_age and 'Age' in df.columns:
            features.append('Age')
        
        scaling = st.checkbox("Apply Feature Scaling", value=True)
        
        st.markdown('<div class="section-header">Algorithm Selection</div>', unsafe_allow_html=True)
        algorithm = st.selectbox("Choose Algorithm", ["K-Means", "DBSCAN"])
        
        if algorithm == "K-Means":
            k = st.slider("Number of Clusters (k)", min_value=2, max_value=10, value=5)
            
            if st.button("Auto-Select k (Silhouette Analysis)"):
                with st.spinner("Computing optimal k..."):
                    k_range, sil_scores, inertias = calculate_silhouette_scores(df, features, scaling)
                    best_k = k_range[np.argmax(sil_scores)]
                    k = best_k
                    st.session_state['auto_k'] = True
                    st.session_state['k_range'] = k_range
                    st.session_state['sil_scores'] = sil_scores
                    st.session_state['inertias'] = inertias
                    st.session_state['best_k'] = best_k
                    st.success(f"Optimal k selected: {best_k}")
        
        else:  # DBSCAN
            eps = st.slider("Epsilon (eps)", min_value=0.1, max_value=2.0, value=0.5, step=0.1)
            min_samples = st.slider("Min Samples", min_value=3, max_value=20, value=5)
            
            if st.button("Suggest eps (K-Distance Plot)"):
                with st.spinner("Computing suggested eps..."):
                    distances, suggested_eps = suggest_dbscan_eps(df, features, min_samples, scaling)
                    eps = suggested_eps
                    st.session_state['suggest_eps'] = True
                    st.session_state['distances'] = distances
                    st.session_state['suggested_eps'] = suggested_eps
                    st.success(f"Suggested eps: {suggested_eps:.3f}")

if df is not None:
    st.markdown('<div class="section-header">Data Preview</div>', unsafe_allow_html=True)
    st.dataframe(df.head(10), use_container_width=True)
    
    if algorithm == "K-Means":
        if st.session_state.get('auto_k', False):
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Elbow Method")
                fig, ax = plt.subplots(figsize=(8, 5))
                ax.plot(st.session_state['k_range'], st.session_state['inertias'], 'bo-', linewidth=2, markersize=8)
                ax.set_xlabel('Number of Clusters (k)')
                ax.set_ylabel('Inertia')
                ax.set_title('Elbow Method for Optimal k')
                ax.grid(True, alpha=0.3)
                ax.set_xticks(st.session_state['k_range'])
                st.pyplot(fig)
            
            with col2:
                st.subheader("Silhouette Analysis")
                fig, ax = plt.subplots(figsize=(8, 5))
                ax.plot(st.session_state['k_range'], st.session_state['sil_scores'], 'ro-', linewidth=2, markersize=8)
                ax.set_xlabel('Number of Clusters (k)')
                ax.set_ylabel('Silhouette Score')
                ax.set_title('Silhouette Analysis for Optimal k')
                ax.grid(True, alpha=0.3)
                ax.set_xticks(st.session_state['k_range'])
                st.pyplot(fig)
        
        labels, X_scaled, scaler, model, centroids = perform_clustering(
            df, features, algorithm, k=k, scaling=scaling
        )
    
    else:  # DBSCAN
        if st.session_state.get('suggest_eps', False):
            st.subheader("K-Distance Plot")
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(st.session_state['distances'])
            ax.set_xlabel('Points')
            ax.set_ylabel(f'{min_samples}-NN Distance')
            ax.set_title('K-Distance Plot for DBSCAN eps Selection')
            ax.grid(True, alpha=0.3)
            ax.axhline(y=st.session_state['suggested_eps'], color='red', linestyle='--', 
                      label=f'Suggested eps: {st.session_state["suggested_eps"]:.3f}')
            ax.legend()
            st.pyplot(fig)
        
        labels, X_scaled, scaler, model, centroids = perform_clustering(
            df, features, algorithm, eps=eps, min_samples=min_samples, scaling=scaling
        )
    
    df_result = df.copy()
    df_result['Cluster'] = labels
    
    # Store results for comparison
    if algorithm == "K-Means":
        st.session_state['kmeans_results'] = {
            'labels': labels,
            'df_result': df_result,
            'centroids': centroids,
            'k': k if algorithm == "K-Means" else None,
            'silhouette': silhouette_score(X_scaled, labels) if len(set(labels)) > 1 else None
        }
    else:
        st.session_state['dbscan_results'] = {
            'labels': labels,
            'df_result': df_result,
            'eps': eps,
            'min_samples': min_samples,
            'n_clusters': len(set(labels)) - (1 if -1 in labels else 0),
            'n_noise': list(labels).count(-1),
            'silhouette': silhouette_score(X_scaled, labels) if len(set(labels)) > 1 and -1 not in labels else None
        }
    
    st.markdown('<div class="section-header">Clustering Results</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("2D Cluster Visualization")
        fig, ax = plt.subplots(figsize=(10, 8))
        
        if algorithm == "K-Means":
            unique_labels = set(labels)
            colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
            
            for i, color in zip(unique_labels, colors):
                cluster_points = df_result[df_result['Cluster'] == i]
                if include_age and 'Age' in df.columns:
                    scatter = ax.scatter(cluster_points[income_col], cluster_points[spending_col], 
                                       c=[color], label=f'Cluster {i}', alpha=0.7, 
                                       s=cluster_points['Age']*2)
                else:
                    ax.scatter(cluster_points[income_col], cluster_points[spending_col], 
                             c=[color], label=f'Cluster {i}', alpha=0.7, s=50)
            
            if centroids is not None:
                ax.scatter(centroids[:, 0], centroids[:, 1], 
                         c='red', marker='x', s=200, linewidths=3, label='Centroids')
        
        else:  # DBSCAN
            unique_labels = set(labels)
            colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
            
            for k, col in zip(unique_labels, colors):
                if k == -1:
                    col = 'black'
                    label = 'Noise'
                    marker = 'x'
                    alpha = 0.5
                else:
                    label = f'Cluster {k}'
                    marker = 'o'
                    alpha = 0.7
                
                class_member_mask = (labels == k)
                cluster_points = df_result[class_member_mask]
                
                if include_age and 'Age' in df.columns:
                    ax.scatter(cluster_points[income_col], cluster_points[spending_col], 
                             c=[col], marker=marker, alpha=alpha, 
                             s=cluster_points['Age']*2, label=label)
                else:
                    ax.scatter(cluster_points[income_col], cluster_points[spending_col], 
                             c=[col], marker=marker, alpha=alpha, s=50, label=label)
        
        ax.set_xlabel(income_col)
        ax.set_ylabel(spending_col)
        ax.set_title(f'{algorithm} Clustering Results')
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    
    with col2:
        st.subheader("Cluster Summary")
        
        if algorithm == "DBSCAN":
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise = list(labels).count(-1)
            st.write(f"Number of clusters: {n_clusters}")
            st.write(f"Number of noise points: {n_noise}")
        
        if len(set(labels)) > 1:
            try:
                sil_score = silhouette_score(X_scaled, labels)
                st.write(f"Silhouette Score: {sil_score:.3f}")
            except:
                st.write("Could not compute silhouette score")
        
        cluster_summary = df_result.groupby('Cluster').agg({
            'Age': ['count', 'mean'] if 'Age' in df.columns else ['count'],
            income_col: 'mean',
            spending_col: 'mean'
        }).round(2)
        
        cluster_summary.columns = ['Size', 'Avg_Age', f'Avg_{income_col}', f'Avg_{spending_col}'] if 'Age' in df.columns else ['Size', f'Avg_{income_col}', f'Avg_{spending_col}']
        cluster_summary = cluster_summary.reset_index()
        
        st.dataframe(cluster_summary)
    
    st.markdown('<div class="section-header">Average Spending Score per Cluster</div>', unsafe_allow_html=True)
    avg_spending = df_result.groupby('Cluster')[spending_col].mean().sort_index()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(range(len(avg_spending)), avg_spending.values, 
                  color=plt.cm.Set1(np.linspace(0, 1, len(avg_spending))), 
                  alpha=0.8, edgecolor='black')
    
    ax.set_xlabel('Cluster')
    ax.set_ylabel(f'Average {spending_col}')
    ax.set_title('Average Spending Score per Cluster')
    ax.set_xticks(range(len(avg_spending)))
    ax.set_xticklabels([f'Cluster {i}' if i != -1 else 'Noise' for i in avg_spending.index])
    ax.grid(True, alpha=0.3, axis='y')
    
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{height:.1f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Algorithm Comparison Section
    if 'kmeans_results' in st.session_state and 'dbscan_results' in st.session_state:
        st.markdown('<div class="section-header">Algorithm Comparison</div>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="comparison-container">
            <h3 style="text-align: center; color: #2c3e50; margin-bottom: 25px;">K-Means vs DBSCAN Comparison</h3>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            kmeans = st.session_state['kmeans_results']
            kmeans_silhouette = f"{kmeans['silhouette']:.3f}" if kmeans['silhouette'] is not None else 'N/A'
            st.markdown(f"""
            <div class="algorithm-card">
                <h4 style="color: #2a5298; margin-bottom: 15px;">K-Means Clustering</h4>
                <p><strong>Number of Clusters:</strong> {kmeans['k']}</p>
                <p><strong>Silhouette Score:</strong> {kmeans_silhouette}</p>
                <p><strong>Data Points:</strong> All assigned to clusters</p>
                <p><strong>Cluster Shapes:</strong> Spherical clusters</p>
                <p><strong>Best For:</strong> Well-separated, similar-sized clusters</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            dbscan = st.session_state['dbscan_results']
            dbscan_silhouette = f"{dbscan['silhouette']:.3f}" if dbscan['silhouette'] is not None else 'N/A'
            st.markdown(f"""
            <div class="algorithm-card">
                <h4 style="color: #2a5298; margin-bottom: 15px;">DBSCAN Clustering</h4>
                <p><strong>Number of Clusters:</strong> {dbscan['n_clusters']}</p>
                <p><strong>Silhouette Score:</strong> {dbscan_silhouette}</p>
                <p><strong>Noise Points:</strong> {dbscan['n_noise']}</p>
                <p><strong>Cluster Shapes:</strong> Arbitrary shapes</p>
                <p><strong>Best For:</strong> Irregular clusters with outliers</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Side-by-side visualization
        st.markdown('<div class="section-header">Side-by-Side Comparison</div>', unsafe_allow_html=True)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # K-Means plot
        kmeans_labels = kmeans['labels']
        unique_labels_k = set(kmeans_labels)
        colors_k = plt.cm.Set1(np.linspace(0, 1, len(unique_labels_k)))
        
        for i, color in zip(unique_labels_k, colors_k):
            cluster_points = df[kmeans_labels == i]
            ax1.scatter(cluster_points[income_col], cluster_points[spending_col], 
                       c=[color], label=f'Cluster {i}', alpha=0.7, s=50)
        
        if kmeans['centroids'] is not None:
            ax1.scatter(kmeans['centroids'][:, 0], kmeans['centroids'][:, 1], 
                       c='red', marker='x', s=200, linewidths=3, label='Centroids')
        
        ax1.set_xlabel(income_col)
        ax1.set_ylabel(spending_col)
        ax1.set_title(f'K-Means (k={kmeans["k"]})')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # DBSCAN plot
        dbscan_labels = dbscan['labels']
        unique_labels_d = set(dbscan_labels)
        colors_d = plt.cm.Set1(np.linspace(0, 1, len(unique_labels_d)))
        
        for k, col in zip(unique_labels_d, colors_d):
            if k == -1:
                col = 'black'
                label = 'Noise'
                marker = 'x'
                alpha = 0.5
            else:
                label = f'Cluster {k}'
                marker = 'o'
                alpha = 0.7
            
            class_member_mask = (dbscan_labels == k)
            cluster_points = df[class_member_mask]
            ax2.scatter(cluster_points[income_col], cluster_points[spending_col], 
                       c=[col], marker=marker, alpha=alpha, s=50, label=label)
        
        ax2.set_xlabel(income_col)
        ax2.set_ylabel(spending_col)
        ax2.set_title(f'DBSCAN (eps={dbscan["eps"]:.2f})')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # Performance metrics comparison
        st.markdown('<div class="section-header">Performance Metrics</div>', unsafe_allow_html=True)
        
        metrics_data = {
            'Metric': ['Number of Clusters', 'Silhouette Score', 'Handles Noise', 'Cluster Shape', 'Parameter Tuning'],
            'K-Means': [
                f"{kmeans['k']}", 
                f"{kmeans['silhouette']:.3f}" if kmeans['silhouette'] is not None else 'N/A',
                'No',
                'Spherical',
                'Easy (k only)'
            ],
            'DBSCAN': [
                f"{dbscan['n_clusters']}", 
                f"{dbscan['silhouette']:.3f}" if dbscan['silhouette'] is not None else 'N/A',
                f"Yes ({dbscan['n_noise']} points)",
                'Arbitrary',
                'Complex (eps, min_samples)'
            ]
        }
        
        metrics_df = pd.DataFrame(metrics_data)
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        
        # Recommendation
        st.markdown("""
        <div class="algorithm-card" style="margin-top: 20px;">
            <h4 style="color: #2a5298;">Recommendation</h4>
            <p>• <strong>Use K-Means</strong> when you need well-defined, spherical clusters and want consistent cluster assignments</p>
            <p>• <strong>Use DBSCAN</strong> when you expect irregular cluster shapes, varying densities, or need to identify outliers</p>
            <p>• For business segmentation, K-Means typically provides more interpretable and actionable customer segments</p>
        </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<div class="section-header">Download Results</div>', unsafe_allow_html=True)
    
    csv_buffer = io.StringIO()
    df_result.to_csv(csv_buffer, index=False)
    csv_data = csv_buffer.getvalue()
    
    st.download_button(
        label="Download Clustered Data (CSV)",
        data=csv_data,
        file_name="clustered_customers.csv",
        mime="text/csv",
        use_container_width=True
    )

else:
    st.error("Please upload the Mall_Customers.csv file to begin analysis.")

# Create clean floating creator banner
st.markdown("""
<style>
    /* Clean Floating Creator Banner */
    .creator-badge {
        position: fixed !important;
        bottom: 20px !important;
        right: 20px !important;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        padding: 10px 18px !important;
        border-radius: 20px !important;
        font-size: 12px !important;
        font-weight: 600 !important;
        box-shadow: 0 3px 15px rgba(0,0,0,0.2) !important;
        z-index: 999999 !important;
        font-family: 'Segoe UI', sans-serif !important;
        animation: fadeInUp 1s ease-out, gentleFloat 4s ease-in-out infinite 1s !important;
        pointer-events: auto !important;
        display: inline-block !important;
        white-space: nowrap !important;
        max-width: none !important;
        width: auto !important;
        height: auto !important;
        margin: 0 !important;
        border: none !important;
        opacity: 0.9 !important;
    }
    
    .creator-badge:hover {
        opacity: 1 !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 5px 20px rgba(0,0,0,0.3) !important;
        transition: all 0.3s ease !important;
    }
    
    @keyframes fadeInUp {
        0% {
            opacity: 0;
            transform: translateY(20px);
        }
        100% {
            opacity: 0.9;
            transform: translateY(0);
        }
    }
    
    @keyframes gentleFloat {
        0%, 100% {
            transform: translateY(0px);
        }
        50% {
            transform: translateY(-4px);
        }
    }
</style>
""", unsafe_allow_html=True)

# Add the banner element separately to avoid white screen
st.markdown('<div class="creator-badge">Created by Aatiqa Sadiq</div>', unsafe_allow_html=True)

