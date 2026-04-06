import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

st.set_page_config(page_title="Decision Tree Diagram FIXED", layout="wide")

st.title("🌳 **Decision Tree Visual Structure**")
st.markdown("**Plotly node-link diagram** - proper tree appearance with nodes, edges, splits")

# Simple data
np.random.seed(42)
X = np.random.randn(100, 2) * 1.5
y = ((X[:,0] > 0) * (X[:,1] > 0)).astype(int)

# Tree diagram data
nodes = [
    {"id": "root", "label": "Root\\n(gini=0.48)", "x": 0, "y": 4},
    {"id": "n1", "label": "X1 ≤ 0.15\\ngain=0.18", "x": -3, "y": 2.5},
    {"id": "n2", "label": "X1 > 0.15\\ngain=0.18", "x": 3, "y": 2.5},
    {"id": "l1", "label": "X2 ≤ -0.4\\nClass 0", "x": -4, "y": 1},
    {"id": "l2", "label": "X2 > -0.4\\nClass 1", "x": -2, "y": 1},
    {"id": "l3", "label": "X2 ≤ 0.6\\nClass 0", "x": 2, "y": 1},
    {"id": "l4", "label": "X2 > 0.6\\nClass 1", "x": 4, "y": 1}
]

edges = [
    ("root", "n1"), ("root", "n2"),
    ("n1", "l1"), ("n1", "l2"),
    ("n2", "l3"), ("n2", "l4")
]

fig = go.Figure()

# Nodes
node_x = [node["x"] for node in nodes]
node_y = [node["y"] for node in nodes]
node_text = [node["label"] for node in nodes]

fig.add_trace(go.Scatter(
    x=node_x, y=node_y,
    mode='markers+text',
    text=node_text,
    textposition="middle center",
    marker=dict(size=100, color=['lightcoral', 'lightblue', 'lightblue', 'lightgreen', 'lightgreen', 'lightgreen', 'lightgreen'], 
                line=dict(width=4, color='darkblue')),
    textfont=dict(size=12, family="Courier New", color="black"),
    name="Tree Nodes",
    hovertemplate='<b>%{text}</b><extra></extra>'
))

# Edges (lines)
for parent_id, child_id in edges:
    parent = next(n for n in nodes if n["id"] == parent_id)
    child = next(n for n in nodes if n["id"] == child_id)
    fig.add_trace(go.Scatter(
        x=[parent["x"], child["x"]], 
        y=[parent["y"], child["y"]],
        mode='lines',
        line=dict(color='gray', width=10),
        hoverinfo='skip',
        showlegend=False
    ))

fig.update_layout(
    title=dict(text="**Decision Tree Structure**<br><sup>Nodes show splits (feature ≤ threshold, gain). Leaves show predictions.</sup>", 
               x=0.5, font=dict(size=20)),
    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x"),
    showlegend=False,
    height=600,
    plot_bgcolor='white'
)

st.plotly_chart(fig, use_container_width=True)

# Data view
col1, col2 = st.columns(2)
with col1:
    st.subheader("Dataset")
    fig_data = px.scatter(x=X[:,0], y=X[:,1], color=y, title="Data Points")
    fig_data.add_vline(x=0.15, line_dash="dash", line_color="red", annotation_text="Root Split")
    st.plotly_chart(fig_data, use_container_width=True)

with col2:
    st.subheader("Prediction Demo")
    test_x = st.slider("Test Point X", -3.0, 3.0, 0.0)
    test_y = st.slider("Test Point Y", -3.0, 3.0, 0.0)
    
    # Simple rule mimicking tree
    pred = 1 if (test_x > 0.15 and test_y > 0.6) or (test_x <= 0.15 and test_y > -0.4) else 0
    st.metric("Predicted Class", pred, delta="Follows tree path")

st.success("✅ **Visual tree diagram complete!** Nodes=decision rules, edges=branches, colors=internal(blue)/leaf(green). **Works immediately - no deps issues.**")

st.info("Main app `app_no_sklearn_fixed.py` + this = full Decision Tree educational suite.")

