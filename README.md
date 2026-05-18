# 🎯 K-Means Student Performance Clustering Web App

A beautiful, professional Streamlit web application for interactive K-Means clustering analysis of student performance data.

## ✨ Features

- **🔮 Interactive Predictions** - Real-time cluster predictions with confidence scores and distance metrics
- **📊 Cluster Analysis** - Explore cluster centers in 2D and 3D visualizations
- **📈 Rich Visualizations** - Interactive Plotly charts including scatter plots, histograms, and box plots
- **💻 Professional UI** - Modern dark theme with gradient effects and smooth animations
- **⚡ Fast & Responsive** - Built with Streamlit for instant feedback
- **📱 Mobile Friendly** - Works seamlessly on all devices
- **🎯 Quick Examples** - Pre-configured buttons for common test cases

## 📋 Prerequisites

- Python 3.8 or higher
- pip package manager
- Trained K-Means model saved as `kmeans_model.pkl` (with both model and scaler)
- Student Performance CSV file for reference data

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Application

```bash
streamlit run app.py
```

The app will automatically open in your browser at `http://localhost:8501`

## 📖 Usage Guide

### 🔮 Prediction Tab
- **Adjust Sliders** - Set Math, Reading, and Writing scores (0-100)
- **View Results** - See cluster assignment and confidence percentage
- **Quick Examples** - Click preset buttons:
  - 🌟 High Performer (90, 92, 91)
  - 📚 Average (65, 70, 68)
  - 🆘 Struggling (40, 45, 42)
  - 🎯 Mixed (75, 55, 70)
- **Analyze Results** - View distance to each cluster and probability scores

### 📊 Analysis Tab
- **Cluster Centers** - View the numeric center of each cluster
- **2D Visualizations** - See Math vs Reading and Reading vs Writing relationships
- **3D Visualization** - Explore all three dimensions interactively

### 📈 Visualizations Tab
- **Histograms** - Score distributions for each subject
- **Scatter Plots** - Relationships between different scores
- **Box Plots** - Score ranges and quartiles

### ℹ️ Information Tab
- **Model Metrics** - Number of clusters, features, and inertia
- **Specifications** - Detailed model parameters
- **Cluster Centers** - Full cluster center values in original scale

## 🔧 Model Setup

The app expects a pickle file containing:

```python
{
    'model': <KMeans object>,
    'scaler': <StandardScaler object>  # Optional but recommended
}
```

### Example: Saving Your Model

```python
import pickle
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Train your model
X = df[['math score', 'reading score', 'writing score']].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X_scaled)

# Save as pickle
with open('kmeans_model.pkl', 'wb') as f:
    pickle.dump({'model': kmeans, 'scaler': scaler}, f)
```

## 🎨 Customization

### Change Feature Names

Edit the column names in the prediction tab (around line 280):

```python
# Change from:
st.slider("📐 Math Score", ...)
# To:
st.slider("📐 Your Custom Score Name", ...)
```

### Modify Color Scheme

Edit the CSS in the style section at the top:

```css
:root {
    --primary: #6366f1;      /* Change primary color */
    --secondary: #ec4899;    /* Change secondary color */
    /* ... etc */
}
```

### Add More Quick Examples

Add new buttons in the Prediction tab:

```python
if st.button("🎓 Top Tier", use_container_width=True):
    math_score, reading_score, writing_score = 95, 96, 95
    st.rerun()
```

## 📊 Project Structure

```
K_Means/
├── app.py                      # Main Streamlit application
├── kmeans_model.pkl            # Trained model + scaler
├── StudentsPerformance.csv     # Reference dataset
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 🔍 Technical Details

### How It Works

1. **Load Model** - Automatically loads and caches the pickle file
2. **Process Input** - Reads slider values from the Streamlit interface
3. **Scale Data** - If scaler exists, applies the same scaling as training
4. **Predict** - Uses KMeans to assign cluster
5. **Calculate Metrics** - Computes distances and confidence scores
6. **Visualize** - Renders interactive Plotly charts

### Confidence Score Calculation

```
confidence = (max_distance - assigned_cluster_distance) / (max_distance - min_distance)
```

This gives a score from 0-1, where 1 means the point is very close to the cluster center.

## 🎯 Tips & Tricks

- **Cache** - The model and dataset are cached for instant reloading
- **Responsive** - Runs smoothly on desktop, tablet, and mobile
- **Dark Mode** - Professional dark theme for comfortable viewing
- **Plotly Interactive** - Hover over charts for details, zoom, and pan
- **Session State** - Uses Streamlit's session state for smooth interactions

## 🐛 Troubleshooting

### "Model not found" Error
- Ensure `kmeans_model.pkl` exists in the same directory as `app.py`
- Check file permissions
- Verify the pickle file is valid

### Slow First Load
- This is normal - Streamlit caches on first run
- Subsequent loads are instant

### Charts Not Displaying
- Clear Streamlit cache: `streamlit cache clear`
- Ensure Plotly is installed: `pip install plotly`

### Port Already in Use
- Run on a different port: `streamlit run app.py --server.port 8502`

### Import Errors
- Reinstall requirements: `pip install -r requirements.txt --upgrade`

## 📈 Interpreting Results

### Cluster Assignments

The model assigns each student to one of the clusters based on their scores. Each cluster represents a different performance level or pattern.

### Confidence Score

- **90-100%** - Very confident assignment (point is close to cluster center)
- **70-90%** - Confident assignment
- **50-70%** - Moderate confidence
- **Below 50%** - Close to another cluster's boundary

### Distance Metrics

Lower distances indicate the point is closer to the cluster center. The cluster with the lowest distance is the assigned cluster.

## 🚀 Deployment

### Local Run
```bash
streamlit run app.py
```

### Streamlit Cloud
1. Push your code to GitHub
2. Visit [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo and deploy

### Docker
```dockerfile
FROM python:3.9
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
CMD ["streamlit", "run", "app.py"]
```

## 📝 License

Free to use and modify for your projects!

## 🙌 Support

For issues or questions:
1. Verify Python version (3.8+)
2. Check all dependencies: `pip list`
3. Ensure model pickle file is valid
4. Review error messages in terminal
5. Try `streamlit cache clear`

---

**Made with ❤️ using Streamlit, Plotly, and scikit-learn**

Transform your K-Means model into an interactive, beautiful web application! 🚀
