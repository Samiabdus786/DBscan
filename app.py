import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="DBSCAN Clustering",
    page_icon="🔴",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
        .prediction-box {
            background: linear-gradient(135deg, #c0392b 0%, #e74c3c 100%);
            padding: 30px; border-radius: 15px; color: white;
            text-align: center; box-shadow: 0 8px 16px rgba(0,0,0,0.2);
        }
        .cluster-info {
            background-color: rgba(255,255,255,0.95);
            padding: 20px; border-radius: 10px;
            margin: 10px 0; border-left: 5px solid #c0392b;
        }
        .noise-box {
            background: linear-gradient(135deg, #636e72, #2d3436);
            padding: 20px; border-radius: 12px; color: white; text-align: center;
        }
        .algo-badge {
            background: #c0392b; color: white; padding: 5px 15px;
            border-radius: 20px; font-size: 13px; font-weight: bold;
        }
    </style>
""", unsafe_allow_html=True)

CLUSTER_INFO = {
    0: {"name": "Dense Core Group A",  "color": "#FF6B6B",
        "description": "Tightly packed high-density customer region",
        "characteristics": ["High mutual proximity", "Core points dominate", "Stable cluster boundary"]},
    1: {"name": "Dense Core Group B",  "color": "#4ECDC4",
        "description": "Second major dense region of customers",
        "characteristics": ["Distinct from Group A", "Moderate density", "Clear separation"]},
    2: {"name": "Dense Core Group C",  "color": "#45B7D1",
        "description": "Third dense customer cluster",
        "characteristics": ["Independent region", "Variable density inside", "Well separated"]},
    3: {"name": "Peripheral Group",    "color": "#FFA07A",
        "description": "Border customers near multiple clusters",
        "characteristics": ["Edge/border points", "Reachable from core", "Context-dependent"]},
    4: {"name": "Sparse Group",        "color": "#98D8C8",
        "description": "Low-density but connected customer group",
        "characteristics": ["Fewer mutual neighbors", "Spread-out region", "Weak density"]},
}

RECOMMENDATIONS = {
    0: "🎯 Core loyal segment — invest in retention programs",
    1: "📈 Growth segment — run targeted seasonal campaigns",
    2: "🎁 Niche segment — craft specialized product bundles",
    3: "🤝 At-risk segment — personalize outreach to prevent churn",
    4: "💎 Emerging segment — nurture with introductory offers",
    -1: "⚠️ Outlier / Noise — review individually; may be data anomalies",
}

@st.cache_data
def load_data():
    return pd.read_csv("Mall_Customers.csv")

@st.cache_resource
def run_dbscan(eps, min_samples):
    df = load_data()
    features = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].values
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(scaled)
    return model, scaler, labels, scaled

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("<span class='algo-badge'>DBSCAN Clustering</span>", unsafe_allow_html=True)
st.title("🔴 Mall Customer Segmentation — DBSCAN")
st.markdown("Discover **arbitrary-shaped clusters** and identify **outlier noise points** automatically.")
st.markdown("---")

df = load_data()

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ DBSCAN Settings")
    eps         = st.slider("Epsilon (ε) — Neighborhood radius", 0.1, 2.0, 0.5, 0.05)
    min_samples = st.slider("Min Samples — Core point threshold", 2, 20, 5)
    st.markdown("---")
    st.markdown("**How DBSCAN works:**")
    st.markdown("""
- Core point: ≥ MinPts in ε-radius  
- Border point: in core's neighborhood  
- Noise point: neither core nor border  
- Clusters = connected dense regions  
    """)
    st.markdown("**Tips:**")
    st.markdown("- Low ε → more clusters / noise\n- High ε → fewer, larger clusters\n- Higher MinPts → denser cores")

model, scaler, labels, scaled = run_dbscan(eps, min_samples)
n_clusters_found = len(set(labels)) - (1 if -1 in labels else 0)
n_noise          = int(np.sum(labels == -1))

# ── Metrics banner ────────────────────────────────────────────────────────────
m1, m2, m3, m4 = st.columns(4)
m1.metric("Customers",        len(df))
m2.metric("Clusters Found",   n_clusters_found)
m3.metric("Noise Points",     n_noise)
m4.metric("Noise %",          f"{n_noise/len(df)*100:.1f}%")
st.markdown("---")

if n_clusters_found == 0:
    st.warning("⚠️ DBSCAN found **no clusters** with current settings. Try increasing ε or decreasing Min Samples.")
    st.stop()

# ── Input + Stats ─────────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1], gap="large")
with col1:
    st.markdown("### 📊 Customer Information")
    age            = st.slider("👤 Age",                     int(df['Age'].min()),               int(df['Age'].max()),               30)
    annual_income  = st.slider("💰 Annual Income (k$)",     int(df['Annual Income (k$)'].min()), int(df['Annual Income (k$)'].max()), 50)
    spending_score = st.slider("🎯 Spending Score (1-100)",  1, 100, 50)
    ca, cb, cc = st.columns(3)
    ca.metric("Age",      f"{age} yrs")
    cb.metric("Income",   f"${annual_income}k")
    cc.metric("Spending", f"{spending_score}/100")

with col2:
    st.markdown("### 📈 Dataset Statistics")
    cx, cy, cz = st.columns(3)
    cx.metric("Total Customers", len(df))
    cy.metric("Avg Age",    f"{df['Age'].mean():.1f} yrs")
    cz.metric("Avg Income", f"${df['Annual Income (k$)'].mean():.1f}k")
    st.markdown("---")
    cp, cq, cr = st.columns(3)
    cp.metric("Min Income",   f"${df['Annual Income (k$)'].min():.0f}k")
    cq.metric("Max Income",   f"${df['Annual Income (k$)'].max():.0f}k")
    cr.metric("Avg Spending", f"{df['Spending Score (1-100)'].mean():.1f}")

st.markdown("---")

# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("🚀 Predict Cluster", use_container_width=True):
    inp        = np.array([[age, annual_income, spending_score]])
    scaled_inp = scaler.transform(inp)

    # Assign by nearest neighbor in scaled space
    dists   = np.linalg.norm(scaled - scaled_inp, axis=1)
    nearest = int(np.argmin(dists))
    cluster = int(labels[nearest])

    if cluster == -1:
        st.markdown("""
            <div class="noise-box">
                <h2 style='margin:0;'>⚠️ Noise / Outlier Detected</h2>
                <h1 style='margin:10px 0;font-size:48px;'>-1</h1>
                <h3>This customer does not belong to any dense cluster</h3>
            </div>""", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.info("**Recommendation:** " + RECOMMENDATIONS[-1])
    else:
        safe_cluster = cluster % len(CLUSTER_INFO)
        details = CLUSTER_INFO[safe_cluster]

        st.markdown(f"""
            <div class="prediction-box">
                <h2 style='margin:0;font-size:26px;'>DBSCAN Cluster Prediction</h2>
                <h1 style='margin:10px 0;font-size:52px;'>Cluster {cluster}</h1>
                <h3 style='font-size:22px;'>{details['name']}</h3>
            </div>""", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        ci1, ci2 = st.columns(2, gap="large")
        with ci1:
            st.markdown("### 📋 Cluster Description")
            st.markdown(f"<div class='cluster-info'><p><strong>{details['description']}</strong></p></div>", unsafe_allow_html=True)
            st.markdown("### 🎯 Key Characteristics")
            for c in details['characteristics']:
                st.markdown(f"• {c}")
        with ci2:
            st.markdown("### 💡 Cluster Insights")
            mask = labels == cluster
            sub  = df[mask]
            st.markdown(f"""
                <div class='cluster-info'>
                    <p><strong>Size:</strong> {mask.sum()} customers ({mask.sum()/len(df)*100:.1f}%)</p>
                    <p><strong>Avg Age:</strong> {sub['Age'].mean():.1f} yrs</p>
                    <p><strong>Avg Income:</strong> ${sub['Annual Income (k$)'].mean():.1f}k</p>
                    <p><strong>Avg Spending:</strong> {sub['Spending Score (1-100)'].mean():.1f}/100</p>
                    <p><strong>Noise Points:</strong> {n_noise} ({n_noise/len(df)*100:.1f}%)</p>
                </div>""", unsafe_allow_html=True)
        st.info(f"**Recommendation:** {RECOMMENDATIONS.get(safe_cluster, '—')}")

    # ── Visualisations ─────────────────────────────────────────────────────────
    st.markdown("### 📊 Visualizations")
    vc1, vc2 = st.columns(2, gap="large")

    color_map = {str(l): ('#636e72' if l == -1 else px.colors.qualitative.Plotly[l % 10]) for l in set(labels)}

    with vc1:
        fig = px.scatter_3d(
            x=df['Age'], y=df['Annual Income (k$)'], z=df['Spending Score (1-100)'],
            color=labels.astype(str),
            color_discrete_map=color_map,
            labels={'x': 'Age', 'y': 'Annual Income (k$)', 'z': 'Spending Score'},
            title='3D DBSCAN Cluster Distribution',
        )
        fig.add_scatter3d(
            x=[age], y=[annual_income], z=[spending_score],
            mode='markers', marker=dict(size=14, color='yellow', symbol='diamond'),
            name='Your Input'
        )
        fig.update_layout(height=500, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with vc2:
        counts = pd.Series(labels).value_counts().sort_index()
        label_names = [('Noise' if i == -1 else f'Cluster {i}') for i in counts.index]
        colors_list = [('#636e72' if i == -1 else px.colors.qualitative.Plotly[i % 10]) for i in counts.index]
        fig_pie = go.Figure(data=[go.Pie(
            labels=label_names, values=counts.values,
            marker=dict(colors=colors_list), textposition='inside'
        )])
        fig_pie.update_layout(title='Customer Distribution (incl. Noise)', height=500)
        st.plotly_chart(fig_pie, use_container_width=True)

    # K-distance plot
    st.markdown("### 📉 K-Distance Plot (for ε selection)")
    nbrs = NearestNeighbors(n_neighbors=min_samples).fit(scaled)
    distances, _ = nbrs.kneighbors(scaled)
    k_distances = np.sort(distances[:, -1])[::-1]
    fig_kd = go.Figure()
    fig_kd.add_trace(go.Scatter(y=k_distances, mode='lines', line=dict(color='#c0392b', width=2)))
    fig_kd.add_hline(y=eps, line_dash="dash", line_color="blue",
                     annotation_text=f"Current ε = {eps}")
    fig_kd.update_layout(title=f'{min_samples}-Distance Graph',
                         xaxis_title='Points (sorted)', yaxis_title='Distance', height=350)
    st.plotly_chart(fig_kd, use_container_width=True)

st.markdown("---")
st.markdown("<div style='text-align:center;color:gray;'>🔴 DBSCAN Clustering | Mall Customer Segmentation</div>", unsafe_allow_html=True)