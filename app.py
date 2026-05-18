import streamlit as st
import pickle
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ============================================
# PAGE CONFIGURATION
# ============================================

st.set_page_config(
    page_title="K-Means Student Performance Clustering",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'About': "Professional K-Means Clustering Analysis for Student Performance"
    }
)

# ============================================
# CUSTOM STYLING
# ============================================

st.markdown("""
    <style>
    /* Root Colors */
    :root {
        --primary: #6366f1;
        --secondary: #ec4899;
        --success: #10b981;
        --warning: #f59e0b;
        --danger: #ef4444;
        --bg: #0f172a;
        --text: #f1f5f9;
    }
    
    /* Main Container */
    .main {
        background: linear-gradient(135deg, #0f172a 0%, #1a1f3a 100%);
    }
    
    /* Header */
    .header-container {
        background: linear-gradient(135deg, #6366f1 0%, #ec4899 100%);
        padding: 3rem 2rem;
        border-radius: 20px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 20px 50px rgba(99, 102, 241, 0.3);
        animation: slideDown 0.6s ease;
    }
    
    .header-container h1 {
        color: white;
        font-size: 3rem;
        margin: 0;
        font-weight: 800;
        text-shadow: 0 2px 10px rgba(0,0,0,0.2);
    }
    
    .header-container p {
        color: rgba(255, 255, 255, 0.95);
        font-size: 1.1rem;
        margin-top: 0.5rem;
        font-weight: 300;
    }
    
    /* Cards */
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #334155 100%);
        padding: 2rem;
        border-radius: 15px;
        border-left: 5px solid #6366f1;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.2);
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-8px);
        border-left-color: #ec4899;
        box-shadow: 0 15px 40px rgba(99, 102, 241, 0.2);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1, #4f46e5);
        color: white;
        border: none;
        padding: 12px 30px;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.3);
        transition: all 0.3s ease;
        width: 100%;
        margin-top: 10px;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #4f46e5, #4338ca);
        box-shadow: 0 10px 30px rgba(99, 102, 241, 0.5);
        transform: translateY(-3px);
    }
    
    /* Sliders */
    .stSlider {
        padding: 1rem 0;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: #1e293b;
        border-radius: 8px;
        padding: 15px 20px;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #6366f1, #4f46e5);
        color: white;
    }
    
    /* Expanders */
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, #1e293b, #334155);
        border-radius: 10px;
        padding: 1.2rem;
        border: 1px solid #475569;
    }
    
    /* Text Formatting */
    h2 {
        color: #f1f5f9;
        font-weight: 800;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #6366f1;
        padding-bottom: 10px;
    }
    
    h3 {
        color: #cbd5e1;
        font-weight: 700;
    }
    
    /* Tables */
    .dataframe {
        background: #1e293b;
        border-radius: 10px;
        border: 1px solid #475569;
    }
    
    /* Info/Success/Error boxes */
    .stSuccess, .stInfo, .stWarning, .stError {
        border-radius: 10px;
        padding: 1.5rem;
        border-left: 5px solid;
    }
    
    @keyframes slideDown {
        from {
            opacity: 0;
            transform: translateY(-20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    </style>
    """, unsafe_allow_html=True)

# ============================================
# LOAD MODEL AND DATA
# ============================================

@st.cache_resource
def load_model():
    """Load the trained K-Means model from pickle file"""
    model_path = Path(__file__).parent / 'kmeans_model.pkl'
    
    try:
        with open(model_path, 'rb') as f:
            kmeans_model = pickle.load(f)
        return kmeans_model, None
    except Exception as e:
        return None, str(e)

@st.cache_resource
def load_scaler():
    """Load the scaler from pickle file"""
    scaler_path = Path(__file__).parent / 'scaler.pkl'
    
    try:
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        return scaler, None
    except Exception as e:
        return None, str(e)

@st.cache_data
def load_csv_data():
    """Load the CSV dataset"""
    csv_path = Path(__file__).parent / 'StudentsPerformance.csv'
    try:
        df = pd.read_csv(csv_path)
        return df
    except Exception as e:
        return None

# Load resources
kmeans_model, model_error = load_model()
scaler, scaler_error = load_scaler()
df = load_csv_data()

# ============================================
# ERROR HANDLING
# ============================================

if model_error:
    st.error(f"❌ Error loading K-Means model: {model_error}")
    st.stop()

if kmeans_model is None:
    st.error("❌ K-Means model not found. Please ensure 'kmeans_model.pkl' exists.")
    st.stop()

if scaler is None:
    st.warning("⚠️ Scaler not found. Using unscaled data for predictions.")
else:
    st.success("✅ Model and Scaler loaded successfully!")


# ============================================
# HEADER
# ============================================

st.markdown("""
    <div class="header-container">
        <h1>🎯 K-Means Student Performance</h1>
        <p>Intelligent Clustering & Analysis of Student Academic Performance</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================
# SIDEBAR
# ============================================

with st.sidebar:
    st.markdown("### 📋 Quick Info")
    st.markdown(f"""
    **Model Status:** ✅ Loaded
    
    **Number of Clusters:** {kmeans_model.n_clusters}
    
    **Features:** {kmeans_model.cluster_centers_.shape[1]}
    
    **Model Inertia:** {kmeans_model.inertia_:.2f}
    """)
    
    st.markdown("---")
    st.markdown("""
    ### 📖 How to Use
    
    1. **Navigate tabs** to explore different features
    2. **Use sliders** in Prediction tab to input scores
    3. **Click buttons** for quick examples
    4. **View visualizations** for insights
    """)

# ============================================
# MAIN TABS
# ============================================

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Predict", "📊 Analysis", "📈 Visualize", "ℹ️ Info"])

# ============================================
# TAB 1: PREDICTION
# ============================================

with tab1:
    st.markdown("## Make a Prediction")
    st.markdown("Use the sliders below to input student scores and get cluster predictions.")
    
    # Initialize variables
    cluster = None
    distances = None
    confidence = 0.5
    max_dist = 0
    min_dist = 0
    
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        st.markdown("### 📝 Enter Scores")
        
        math_score = st.slider(
            "📐 Math Score",
            min_value=0,
            max_value=100,
            value=50,
            step=1,
            help="Student's math score (0-100)"
        )
        
        reading_score = st.slider(
            "📖 Reading Score",
            min_value=0,
            max_value=100,
            value=50,
            step=1,
            help="Student's reading score (0-100)"
        )
        
        writing_score = st.slider(
            "✍️ Writing Score",
            min_value=0,
            max_value=100,
            value=50,
            step=1,
            help="Student's writing score (0-100)"
        )
        
        st.markdown("---")
        
        # Quick example buttons
        st.markdown("### ⚡ Quick Examples")
        
        col_ex1, col_ex2 = st.columns(2, gap="small")
        
        with col_ex1:
            if st.button("🌟 High Performer", use_container_width=True):
                math_score, reading_score, writing_score = 90, 92, 91
                st.rerun()
                
            if st.button("📚 Average", use_container_width=True):
                math_score, reading_score, writing_score = 65, 70, 68
                st.rerun()
        
        with col_ex2:
            if st.button("🆘 Struggling", use_container_width=True):
                math_score, reading_score, writing_score = 40, 45, 42
                st.rerun()
                
            if st.button("🎯 Mixed", use_container_width=True):
                math_score, reading_score, writing_score = 75, 55, 70
                st.rerun()
    
    with col2:
        st.markdown("### 🎯 Prediction Result")
        
        # Make prediction
        input_data = np.array([[math_score, reading_score, writing_score]])
        
        try:
            # Scale if scaler exists
            if scaler is not None:
                input_scaled = scaler.transform(input_data)
            else:
                input_scaled = input_data
            
            # Predict
            cluster = kmeans_model.predict(input_scaled)[0]
            distances = kmeans_model.transform(input_scaled)[0]
            
            # Calculate confidence
            min_dist = np.min(distances)
            max_dist = np.max(distances)
            if max_dist > min_dist:
                confidence = (max_dist - distances[cluster]) / (max_dist - min_dist)
            else:
                confidence = 0.5
            
            # Display results
            col_res1, col_res2, col_res3 = st.columns(3)
            
            with col_res1:
                st.metric("🎯 Cluster", f"{cluster}", delta=None)
            
            with col_res2:
                st.metric("💪 Confidence", f"{int(confidence*100)}%", delta=None)
            
            with col_res3:
                st.metric("📍 Min Distance", f"{min_dist:.2f}", delta=None)
            
            st.markdown("---")
            
            # Input summary
            st.markdown("### 📋 Input Summary")
            summary_data = {
                'Metric': ['Math Score', 'Reading Score', 'Writing Score', 'Average', 'Std Dev'],
                'Value': [
                    math_score,
                    reading_score,
                    writing_score,
                    f"{np.mean([math_score, reading_score, writing_score]):.1f}",
                    f"{np.std([math_score, reading_score, writing_score]):.1f}"
                ]
            }
            st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)
        
        except Exception as e:
            st.error(f"❌ Error making prediction: {str(e)}")
            cluster = None
            distances = None
    
    st.markdown("---")
    
    # Detailed analysis
    st.markdown("### 📊 Detailed Analysis")
    
    if distances is not None and cluster is not None:
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            # Distance chart
            dist_df = pd.DataFrame({
                'Cluster': [f'Cluster {i}' for i in range(len(distances))],
                'Distance': distances
            })
            
            fig_dist = px.bar(
                dist_df,
                x='Cluster',
                y='Distance',
                color='Distance',
                color_continuous_scale='Viridis',
                title="Distance to Each Cluster",
                labels={'Distance': 'Euclidean Distance'}
            )
            fig_dist.update_layout(
                height=350,
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0.05)',
                showlegend=False
            )
            st.plotly_chart(fig_dist, use_container_width=True)
        
        with col_chart2:
            # Confidence scores chart
            scores = []
            min_dist = np.min(distances)
            max_dist = np.max(distances)
            
            for i, dist in enumerate(distances):
                if max_dist > min_dist:
                    score = (max_dist - dist) / (max_dist - min_dist)
                else:
                    score = 0
                scores.append(max(0, min(1, score)))
            
            score_df = pd.DataFrame({
                'Cluster': [f'Cluster {i}' for i in range(len(scores))],
                'Score': scores
            })
            
            fig_scores = px.pie(
                score_df,
                values='Score',
                names='Cluster',
                title="Cluster Probability Scores",
                color_discrete_sequence=['#6366f1', '#ec4899', '#10b981', '#f59e0b', '#ef4444'][:len(scores)]
            )
            fig_scores.update_layout(
                height=350,
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0.05)'
            )
            st.plotly_chart(fig_scores, use_container_width=True)
    else:
        st.warning("⚠️ Unable to display detailed analysis. Please check prediction inputs.")

# ============================================
# TAB 2: CLUSTER ANALYSIS
# ============================================

with tab2:
    st.markdown("## Cluster Analysis")
    st.markdown("Explore the characteristics and centers of each cluster.")
    
    try:
        centers = kmeans_model.cluster_centers_
        n_clusters = kmeans_model.n_clusters
        
        # If scaler exists, inverse transform to get original scale
        if scaler is not None:
            centers_original = scaler.inverse_transform(centers)
        else:
            centers_original = centers
        
        st.markdown("### 📊 Cluster Centers (Original Scale)")
        
        centers_df = pd.DataFrame(
            centers_original,
            columns=['Math Score', 'Reading Score', 'Writing Score']
        )
        centers_df.index = [f'Cluster {i}' for i in range(n_clusters)]
        centers_df = centers_df.round(2)
        
        st.dataframe(centers_df, use_container_width=True)
        
        st.markdown("---")
        st.markdown("### 📈 Cluster Center Visualizations")
        
        col_vis1, col_vis2 = st.columns(2)
        
        with col_vis1:
            # Math vs Reading
            fig_mr = px.scatter(
                x=centers_original[:, 0],
                y=centers_original[:, 1],
                text=[f"C{i}" for i in range(n_clusters)],
                labels={'x': 'Math Score', 'y': 'Reading Score'},
                title="Math vs Reading Scores",
                color=np.arange(n_clusters),
                color_continuous_scale='Viridis'
            )
            fig_mr.update_traces(
                textposition='top center',
                marker=dict(size=15),
                textfont=dict(size=16, color='white')
            )
            fig_mr.update_layout(
                height=400,
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0.05)',
                showlegend=False
            )
            st.plotly_chart(fig_mr, use_container_width=True)
        
        with col_vis2:
            # Reading vs Writing
            fig_rw = px.scatter(
                x=centers_original[:, 1],
                y=centers_original[:, 2],
                text=[f"C{i}" for i in range(n_clusters)],
                labels={'x': 'Reading Score', 'y': 'Writing Score'},
                title="Reading vs Writing Scores",
                color=np.arange(n_clusters),
                color_continuous_scale='Viridis'
            )
            fig_rw.update_traces(
                textposition='top center',
                marker=dict(size=15),
                textfont=dict(size=16, color='white')
            )
            fig_rw.update_layout(
                height=400,
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0.05)',
                showlegend=False
            )
            st.plotly_chart(fig_rw, use_container_width=True)
        
        st.markdown("---")
        st.markdown("### 3️⃣ 3D Cluster Visualization")
        
        # 3D scatter plot
        fig_3d = go.Figure(data=[go.Scatter3d(
            x=centers_original[:, 0],
            y=centers_original[:, 1],
            z=centers_original[:, 2],
            mode='markers+text',
            text=[f"Cluster {i}" for i in range(n_clusters)],
            textposition="top center",
            marker=dict(
                size=12,
                color=np.arange(n_clusters),
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Cluster")
            ),
            textfont=dict(size=12, color='white')
        )])
        
        fig_3d.update_layout(
            title="3D Cluster Centers Visualization",
            scene=dict(
                xaxis_title='Math Score',
                yaxis_title='Reading Score',
                zaxis_title='Writing Score',
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.3)
                )
            ),
            height=550,
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0.05)'
        )
        st.plotly_chart(fig_3d, use_container_width=True)
    
    except Exception as e:
        st.error(f"Error in cluster analysis: {str(e)}")

# ============================================
# TAB 3: VISUALIZATIONS
# ============================================

with tab3:
    st.markdown("## Data Visualizations")
    
    if df is not None:
        st.markdown("Explore the distribution and relationships in the student performance data.")
        
        try:
            st.markdown("### 📊 Score Distributions")
            
            col_hist1, col_hist2, col_hist3 = st.columns(3)
            
            with col_hist1:
                fig_math = px.histogram(
                    df,
                    x='math score',
                    nbins=20,
                    title="Math Score Distribution",
                    color_discrete_sequence=['#6366f1']
                )
                fig_math.update_layout(
                    height=350,
                    template='plotly_dark',
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0.05)',
                    showlegend=False
                )
                st.plotly_chart(fig_math, use_container_width=True)
            
            with col_hist2:
                fig_reading = px.histogram(
                    df,
                    x='reading score',
                    nbins=20,
                    title="Reading Score Distribution",
                    color_discrete_sequence=['#ec4899']
                )
                fig_reading.update_layout(
                    height=350,
                    template='plotly_dark',
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0.05)',
                    showlegend=False
                )
                st.plotly_chart(fig_reading, use_container_width=True)
            
            with col_hist3:
                fig_writing = px.histogram(
                    df,
                    x='writing score',
                    nbins=20,
                    title="Writing Score Distribution",
                    color_discrete_sequence=['#10b981']
                )
                fig_writing.update_layout(
                    height=350,
                    template='plotly_dark',
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0.05)',
                    showlegend=False
                )
                st.plotly_chart(fig_writing, use_container_width=True)
            
            st.markdown("---")
            st.markdown("### 🔗 Score Relationships")
            
            col_scatter1, col_scatter2 = st.columns(2)
            
            with col_scatter1:
                fig_mr_scatter = px.scatter(
                    df,
                    x='math score',
                    y='reading score',
                    title="Math vs Reading Scores",
                    opacity=0.6,
                    color_discrete_sequence=['#6366f1']
                )
                fig_mr_scatter.update_layout(
                    height=400,
                    template='plotly_dark',
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0.05)'
                )
                st.plotly_chart(fig_mr_scatter, use_container_width=True)
            
            with col_scatter2:
                fig_rw_scatter = px.scatter(
                    df,
                    x='reading score',
                    y='writing score',
                    title="Reading vs Writing Scores",
                    opacity=0.6,
                    color_discrete_sequence=['#ec4899']
                )
                fig_rw_scatter.update_layout(
                    height=400,
                    template='plotly_dark',
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0.05)'
                )
                st.plotly_chart(fig_rw_scatter, use_container_width=True)
            
            st.markdown("---")
            st.markdown("### 📈 Box Plots (Score Ranges)")
            
            # Prepare data for box plots
            box_data = pd.DataFrame({
                'Math Score': df['math score'],
                'Reading Score': df['reading score'],
                'Writing Score': df['writing score']
            })
            
            fig_box = go.Figure(data=[
                go.Box(y=df['math score'], name='Math', marker_color='#6366f1'),
                go.Box(y=df['reading score'], name='Reading', marker_color='#ec4899'),
                go.Box(y=df['writing score'], name='Writing', marker_color='#10b981')
            ])
            
            fig_box.update_layout(
                title="Score Ranges",
                template='plotly_dark',
                height=400,
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0.05)'
            )
            st.plotly_chart(fig_box, use_container_width=True)
        
        except Exception as e:
            st.error(f"Error creating visualizations: {str(e)}")
    else:
        st.warning("📊 CSV file not found. Some visualizations are unavailable.")

# ============================================
# TAB 4: MODEL INFORMATION
# ============================================

with tab4:
    st.markdown("## Model Information")
    
    col_info1, col_info2, col_info3 = st.columns(3)
    
    with col_info1:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size: 2rem; margin-bottom: 10px;">🎯</div>
            <div style="font-size: 0.9rem; color: #cbd5e1; margin-bottom: 5px;">Clusters</div>
            <div style="font-size: 2rem; color: #6366f1; font-weight: 700;">
        """ + str(kmeans_model.n_clusters) + """
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col_info2:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size: 2rem; margin-bottom: 10px;">📊</div>
            <div style="font-size: 0.9rem; color: #cbd5e1; margin-bottom: 5px;">Features</div>
            <div style="font-size: 2rem; color: #ec4899; font-weight: 700;">
        """ + str(kmeans_model.cluster_centers_.shape[1]) + """
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col_info3:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size: 2rem; margin-bottom: 10px;">⚡</div>
            <div style="font-size: 0.9rem; color: #cbd5e1; margin-bottom: 5px;">Inertia</div>
            <div style="font-size: 2rem; color: #10b981; font-weight: 700;">
        """ + f"{kmeans_model.inertia_:.0f}" + """
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### 📋 Model Specifications")
    
    spec_data = {
        'Parameter': ['Number of Clusters', 'Number of Features', 'Inertia', 'Iterations'],
        'Value': [
            kmeans_model.n_clusters,
            kmeans_model.cluster_centers_.shape[1],
            f"{kmeans_model.inertia_:.2f}",
            kmeans_model.n_iter_ if hasattr(kmeans_model, 'n_iter_') else 'N/A'
        ]
    }
    
    st.dataframe(pd.DataFrame(spec_data), use_container_width=True, hide_index=True)
    
    st.markdown("---")
    st.markdown("### 🔢 Cluster Centers (Original Scale)")
    
    if scaler is not None:
        centers_original = scaler.inverse_transform(kmeans_model.cluster_centers_)
    else:
        centers_original = kmeans_model.cluster_centers_
    
    centers_info_df = pd.DataFrame(
        centers_original,
        columns=['Math Score', 'Reading Score', 'Writing Score']
    )
    centers_info_df.index = [f'Cluster {i}' for i in range(kmeans_model.n_clusters)]
    centers_info_df = centers_info_df.round(2)
    
    st.dataframe(centers_info_df, use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 📖 About This Application")
    
    st.info("""
    **🎯 K-Means Student Performance Clustering**
    
    This professional web application provides:
    - 🔮 Real-time cluster predictions with confidence scores
    - 📊 Detailed statistical analysis and cluster centers
    - 📈 Interactive visualizations with Plotly
    - 🎯 3D cluster center exploration
    - ℹ️ Complete model information
    
    **Features:**
    - Input student scores using interactive sliders
    - Instant cluster assignment with probability scores
    - Distance metrics for each cluster
    - Beautiful dark-themed UI
    - Responsive design for all devices
    
    Built with ❤️ using Streamlit, Plotly, and scikit-learn.
    """)

# ============================================
# FOOTER
# ============================================

st.markdown("---")
st.markdown("""
    <div style='text-align: center; padding: 20px; color: #cbd5e1; font-size: 0.9rem;'>
    <p>🎯 K-Means Student Performance Analysis • Made with ❤️ for Data Science</p>
    </div>
    """, unsafe_allow_html=True)