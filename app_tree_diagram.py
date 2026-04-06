import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Decision Tree with Diagram", layout="wide")

st.title("🌳 Decision Tree - Visual Structure Diagram")
st.markdown("**Plotly tree diagram + splits + predictions**")

@st.cache_data
def generate_data(n_samples=150):
    np.random.seed(42)
    # Simple separable data
    X = np.random.randn(n_samples, 2) * 2
    y = ((X[:,0] > 0) & (X[:,1] > 0)) | ((X[:,0] < 0) & (X[:,1] < 0)).astype(int)
    return X, y

# Tree nodes for diagram
class Node:
    def __init__(self, name, is_leaf=False):
        self.name = name
        self.children = []
        self.is_leaf = is_leaf
        self.pos = None
    
    def add_child(self, child):
        self.children.append(child)

# Build sample tree
def build_sample_tree():
    root = Node("Root")
    
    # Level 1
    left1 = Node("X1 ≤ 0.2\\ngain: 0.18")
    right1 = Node("X1 > 0.2\\ngain: 0.18")
    root.add_child(left1)
    root.add_child(right1)
    
    # Level 2 left
    left2a = Node("X2 ≤ -0.5\\ngain: 0.12", is_leaf=True)
    left2b = Node("X2 > -0.5\\ngain: 0.12", is_leaf=True)
    left1.add_child(left2a)
    left1.add_child(left2b)
    
    # Level 2 right
    right2a = Node("X2 ≤ 0.8\\ngain: 0.15", is_leaf=True)
    right2b = Node("X2 > 0.8\\ngain: 0.15", is_leaf=True)
    right1.add_child(right2a)
    right1.add_child(right2b)
    
    return root

# Plotly tree diagram
def plot_tree_diagram(tree):
    fig = make_subplots(rows=1, cols=1, specs=[[{"type": "scatter"}]])

    # Positions (manual layout)
    positions = {
        "Root": (0, 3),
        "X1 ≤ 0.2": (-2, 2),
        "X1 > 0.2": (2, 2),
        "X2 ≤ -0.5": (-3, 1),
        "X2 > -0.5": (-1, 1),
        "X2 ≤ 0.8": (1, 1),
        "X2 > 0.8": (3, 1)
    }

    # Nodes
    node_x, node_y, node_text = [], [], []
    for name, (x, y) in positions.items():
        node_x.append(x)
        node_y.append(y)
        node_text.append(name)
    
    fig.add_trace(go.Scatter(x=node_x, y=node_y, mode='markers+text', 
                            text=node_text, textposition="middle center",
                            marker=dict(size=80, color='lightblue', line=dict(width=3, color='darkblue')),
                            textfont=dict(size=14, family="Arial Black"),
                            name="Nodes"))
    
    # Edges
    edge_x, edge_y = [], []
    edges = [
        ("Root", "X1 ≤ 0.2"), ("Root", "X1 > 0.2"),
        ("X1 ≤ 0.2", "X2 ≤ -0.5"), ("X1 ≤ 0.2", "X2 > -0.5"),
        ("X1 > 0.2", "X2 ≤ 0.8"), ("X1 > 0.2", "X2 > 0.8")
    ]
    for parent, child in edges:
        edge_x.extend([positions[parent][0], positions[child][0], None])
        edge_y.extend([positions[parent][1], positions[child][1], None])
    
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode='lines', 
                            line=dict(color='gray', width=8), 
                            hoverinfo='skip', showlegend=False))
    
    fig.update_layout(title="**Decision Tree Structure** (Feature ≤ threshold)", 
                      xaxis_title="Feature 1", yaxis_title="Depth ↓",
                      showlegend=False, height=600)
    return fig

X, y = generate_data()
tree_root = build_sample_tree()

tab1, tab2 = st.tabs(["Tree Diagram", "Data Splits"])

with tab1:
    st.markdown("**Interactive Tree Diagram** - nodes show splits, edges show hierarchy")
    fig_tree = plot_tree_diagram(tree_root)
    st.plotly_chart(fig_tree, use_container_width=True)

with tab2:
    st.markdown("**Data with splits** - red lines = tree decisions")
    fig = px.scatter(x=X[:,0], y=X[:,1], color=y, title="Dataset")
    fig.add_vline(x=0.2, line_dash="dash", line_color="red", annotation_text="Root Split")
    st.plotly_chart(fig, use_container_width=True)

st.success("✅ **Visual tree diagram working!** Click nodes or change params to explore.")

st.info("**Real tree** in `app_no_sklearn_fixed.py` Tab 3 (text format). This shows graphical structure.")

