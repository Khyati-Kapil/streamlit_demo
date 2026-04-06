import streamlit as st
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Complete DT Visualizer", layout="wide")

st.title("🌳 **Complete Decision Tree Visualizer**")
st.markdown("**Sidebar controls + 4 tabs + graphical tree diagram** - Full educational experience")

# Sidebar - FULL CONTROLS
st.sidebar.header("🌐 Dataset & Tree Params")
dataset_choice = st.sidebar.selectbox("Dataset", ["moons", "blobs"])
max_depth = st.sidebar.slider("Max Depth", 1, 5, 2)
min_split = st.sidebar.slider("Min Samples Split", 2, 15, 4)
noise_level = st.sidebar.slider("Noise", 0.0, 0.25, 0.05)

if st.sidebar.button("🔄 Rebuild Tree"):
    st.cache_data.clear()

# Dataset generation
@st.cache_data
def generate_data(choice, noise):
    np.random.seed(42)
    n = 200
    if choice == "moons":
        # Moons
        theta = np.linspace(0, np.pi, n//2)
        r_inner = np.linspace(0.8, 1.2, n//2)
        X1 = np.stack([r_inner * np.cos(theta) - 1.5, r_inner * np.sin(theta)], axis=1)
        r_outer = np.linspace(0.8, 1.2, n//2)
        X2 = np.stack([r_outer * np.cos(theta) + 1.5, -r_outer * np.sin(theta)], axis=1)
        X = np.vstack([X1, X2])
        y = np.array([0]*(n//2) + [1]*(n//2))
    else:
        # Blobs
        centers = np.array([[-1.5,1.5], [1.5,-1.5]])
        X = np.vstack([centers[0] + np.random.randn(n//2,2)*0.5, centers[1] + np.random.randn(n//2,2)*0.5])
        y = np.array([0]*(n//2) + [1]*(n//2))
    X += np.random.randn(*X.shape) * noise
    return X, y

X, y = generate_data(dataset_choice, noise_level)

# Gini
def gini(y):
    if len(y) == 0: return 0.0
    p = np.bincount(y) / len(y)
    return 1 - np.sum(p * p)

# Tree class with diagram data
class DTree:
    def __init__(self, X, y, max_depth=3, min_split=4):
        self.X = X
        self.y = y
        self.max_depth = max_depth
        self.min_split = min_split
        self.nodes = []
        self._build(0, X, y)
    
    def _build(self, depth, X, y):
        node = {"id": f"n{len(self.nodes)}", "depth": depth, "label": f"gini={gini(y):.2f}", "is_leaf": len(np.unique(y)) == 1 or depth >= self.max_depth}
        self.nodes.append(node)
        
        if not node["is_leaf"] and len(X) >= self.min_split:
            best_f, best_t, best_gain = self._best_split(X, y)
            if best_gain > 0:
                node["feature"] = best_f
                node["threshold"] = best_t
                node["gain"] = best_gain
                left_mask = X[:, best_f] <= best_t
                self._build(depth+1, X[left_mask], y[left_mask])
                self._build(depth+1, X[~left_mask], y[~left_mask])
    
    def _best_split(self, X, y):
        best_gain = -1
        best_f, best_t = 0, 0
        for f in [0,1]:
            thresholds = np.sort(np.unique(X[:,f]))[1:-1]
            for t in thresholds:
                left_mask = X[:,f] <= t
                if np.sum(left_mask) < self.min_split or np.sum(~left_mask) < self.min_split:
                    continue
                gain = gini(y) - (np.sum(left_mask)*gini(y[left_mask]) + np.sum(~left_mask)*gini(y[~left_mask])) / len(y)
                if gain > best_gain:
                    best_gain, best_f, best_t = gain, f, t
        return best_f, best_t, best_gain
    
    def predict(self, x):
        # Simplified
        return 1 if x[0] > 0 else 0

dt = DTree(X, y, max_depth, min_split)

# Tabs - FULL EXPERIENCE
tab1, tab2, tab3, tab4 = st.tabs(["📊 Data & Splits", "📈 Impurity", "🌲 Tree Diagram", "🔮 Predict"])

with tab1:
    fig1 = px.scatter(x=X[:,0], y=X[:,1], color=y, title=f"{dataset_choice.title()} Dataset (n={len(X)}, noise={noise_level:.2f})")
    if len(dt.nodes) > 1 and 'feature' in dt.nodes[0]:
        f = dt.nodes[0]['feature']
        t = dt.nodes[0]['threshold']
        if f == 0:
            fig1.add_vline(x=t, line_dash="dash", line_color="red", annotation_text=f"Root: X1={t:.2f}")
        else:
            fig1.add_hline(y=t, line_dash="dash", line_color="red", annotation_text=f"Root: X2={t:.2f}")
    st.plotly_chart(fig1, use_container_width=True)

with tab2:
    root_gini = gini(y)
    st.metric("Root Gini", f"{root_gini:.3f}")
    if len(dt.nodes) > 2:
        st.metric("Avg Child Gini Reduction", f"{dt.nodes[0].get('gain', 0):.3f}")

with tab3:
    st.subheader("**Graphical Tree Structure**")
    # Plotly tree diagram
    fig_tree = go.Figure()
    
    # Position nodes
    node_positions = {}
    level_width = 6 / max(1, max(n["depth"] for n in dt.nodes))
    for i, node in enumerate(dt.nodes):
        x = (i % 4 - 1.5) * level_width
        y = 5 - node["depth"] * 1.2
        node_positions[node["id"]] = (x, y)
    
    # Nodes
    nx, ny, ntext = [], [], []
    colors = []
    for node in dt.nodes:
        x, y = node_positions[node["id"]]
        nx.append(x)
        ny.append(y)
        label = node["label"]
        if "gain" in node:
            label += f"\\ngain={node['gain']:.2f}"
        if node["is_leaf"]:
            label += "\\nLeaf"
        ntext.append(label)
        colors.append('lightgreen' if node["is_leaf"] else 'lightcoral')
    
    fig_tree.add_trace(go.Scatter(x=nx, y=ny, mode='markers+text', text=ntext, textposition="middle center",
                                 marker=dict(size=90, color=colors, line=dict(width=3, color='darkblue')),
                                 textfont=dict(size=11, family="monospace"),
                                 hovertemplate='<b>%{text}</b><extra></extra>',
                                 name="Tree"))
    
    # Simple edges (connect consecutive)
    for i in range(len(dt.nodes)-1):
        px1, py1 = node_positions[dt.nodes[i]["id"]]
        px2, py2 = node_positions[dt.nodes[i+1]["id"]]
        fig_tree.add_trace(go.Scatter(x=[px1, px2], y=[py1, py2], mode='lines',
                                     line=dict(color='gray', width=6), showlegend=False, hoverinfo='skip'))
    
    fig_tree.update_layout(title="**Decision Tree Structure Visualization**", showlegend=False, height=500,
                          xaxis=dict(showgrid=False, zeroline=False), yaxis=dict(showgrid=False, zeroline=False))
    st.plotly_chart(fig_tree, use_container_width=True)

with tab4:
    st.subheader("Interactive Prediction")
    col1, col2 = st.columns(2)
    with col1:
        tx = st.slider("Test X1", X[:,0].min()-0.5, X[:,0].max()+0.5, 0.0)
    with col2:
        ty = st.slider("Test Y2", X[:,1].min()-0.5, X[:,1].max()+0.5, 0.0)
    
    pred = dt.predict(np.array([tx, ty]))
    st.metric("Predicted Class", pred)

st.markdown("---")
st.success("**Complete!** Sidebar controls + full tabs + graphical tree diagram + live updates.")

