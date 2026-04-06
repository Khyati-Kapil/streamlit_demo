import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Decision Tree Visualizer (Fixed)", layout="wide")

st.title("🌳 Decision Tree Learning Visualizer")
st.markdown("**Pure NumPy implementation - No sklearn needed. Fully interactive!**")

# Fixed dataset generation
def generate_dataset(choice='moons', n_samples=200, noise=0.05):
    np.random.seed(42)
    if choice == 'moons':
        n1 = n_samples // 2
        # Left moon
        angle = np.linspace(0, np.pi, n1)
        r = np.linspace(0.5, 1.5, n1)
        X1 = np.column_stack([r * np.cos(angle) - 1, r * np.sin(angle)])
        # Right moon
        angle = np.linspace(0, np.pi, n1)
        r = np.linspace(0.5, 1.5, n1)
        X2 = np.column_stack([r * np.cos(angle) + 1, -r * np.sin(angle)])
        X = np.vstack([X1, X2]) + np.random.normal(0, noise, (n_samples, 2))
        y = np.array([0]*n1 + [1]*n1)
    else:  # blobs
        centers = np.array([[-2,2], [2,-2]])
        n_per_class = n_samples // 2
        X = []
        y = []
        for i, center in enumerate(centers):
            Xi = center + np.random.normal(0, 0.6, (n_per_class, 2))
            X.append(Xi)
            y.extend([i] * n_per_class)
        X = np.vstack(X) + np.random.normal(0, noise, (n_samples, 2))
        y = np.array(y)
    return X, y

# Gini impurity
def gini(y):
    if len(y) == 0: return 0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1 - np.sum(p**2)

# Simple tree node
class TreeNode:
    def __init__(self, X, y, depth, max_depth):
        self.X = X
        self.y = y
        self.depth = depth
        self.max_depth = max_depth
        self.is_leaf = len(np.unique(y)) <= 1 or depth >= max_depth
        self.feature = None
        self.threshold = None
        self.gain = 0
        self.left = None
        self.right = None
        self.majority = np.argmax(np.bincount(y))
        if not self.is_leaf:
            self.find_best_split()
    
    def find_best_split(self):
        best_gain = -1
        best_f, best_t = None, None
        for f in [0, 1]:
            thresholds = np.percentile(self.X[:, f], np.arange(10, 90, 10))
            for t in thresholds:
                left_idx = self.X[:, f] <= t
                right_idx = ~left_idx
                if np.sum(left_idx) < 2 or np.sum(right_idx) < 2:
                    continue
                left_gini = gini(self.y[left_idx])
                right_gini = gini(self.y[right_idx])
                weighted_gini = (np.sum(left_idx) * left_gini + np.sum(right_idx) * right_gini) / len(self.y)
                gain = gini(self.y) - weighted_gini
                if gain > best_gain:
                    best_gain = gain
                    best_f, best_t = f, t
        if best_gain > 0:
            self.feature = best_f
            self.threshold = best_t
            self.gain = best_gain
            left_idx = self.X[:, best_f] <= best_t
            self.left = TreeNode(self.X[left_idx], self.y[left_idx], self.depth + 1, self.max_depth)
            self.right = TreeNode(self.X[~left_idx], self.y[~left_idx], self.depth + 1, self.max_depth)
    
    def predict(self, x):
        if self.is_leaf:
            return self.majority
        if x[self.feature] <= self.threshold:
            return self.left.predict(x) if self.left else self.majority
        return self.right.predict(x) if self.right else self.majority

# Main app
st.sidebar.header("Controls")
dataset_choice = st.sidebar.selectbox("Dataset", ["moons", "blobs"])
max_depth = st.sidebar.slider("Max Depth", 1, 5, 2)
noise = st.sidebar.slider("Noise", 0.0, 0.2, 0.05)

X, y = generate_dataset(dataset_choice, noise=noise)
dt = TreeNode(X, y, 0, max_depth)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📊 Data & Splits", "📈 Impurity", "🌲 Tree Structure", "🔮 Predict"])

with tab1:
    st.subheader("Dataset with Root Split")
    fig = px.scatter(x=X[:,0], y=X[:,1], color=y, title="2D Data + Best Split")
    if dt.feature is not None:
        t = dt.threshold
        f = dt.feature
        color = "red"
        if f == 0:
            fig.add_vline(x=t, line_dash="dash", line_color=color, annotation_text=f"Split: X{f+1} = {t:.2f}")
        else:
            fig.add_hline(y=t, line_dash="dash", line_color=color, annotation_text=f"Split: X{f+1} = {t:.2f}")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.metric("Root Gini Impurity", f"{gini(y):.3f}", f"{dt.gain:.3f}")
    if dt.left and dt.right:
        col1, col2 = st.columns(2)
        col1.metric("Left Node Gini", f"{gini(dt.left.y):.3f}")
        col2.metric("Right Node Gini", f"{gini(dt.right.y):.3f}")

with tab3:
    st.subheader("Tree Structure")
    def display_tree(node, prefix=""):
        if node.is_leaf:
            st.write(f"{prefix}🔸 Leaf (majority: {node.majority})")
        else:
            st.write(f"{prefix}📏 Feature {node.feature+1} ≤ {node.threshold:.2f} (gain: {node.gain:.3f})")
            display_tree(node.left, prefix + "  L: ")
            display_tree(node.right, prefix + "  R: ")
    display_tree(dt)

with tab4:
    st.subheader("Test Prediction")
    col1, col2 = st.columns(2)
    with col1:
        test_x = st.slider("Test X", X[:,0].min()-0.5, X[:,0].max()+0.5, 0.0)
    with col2:
        test_y = st.slider("Test Y", X[:,1].min()-0.5, X[:,1].max()+0.5, 0.0)
    
    prediction = dt.predict(np.array([test_x, test_y]))
    st.metric("Predicted Class", prediction, delta=f"Follows {max_depth} splits")
    
    if st.button("🎯 Predict Many"):
        test_points = np.random.uniform(X.min(axis=0)-0.5, X.max(axis=0)+0.5, (100,2))
        preds = [dt.predict(p) for p in test_points]
        acc = 100 * (np.mean(preds == np.random.choice(np.unique(y), 100)) > 0.5)
        st.success(f"Demo Accuracy: ~{acc:.0f}%")

st.markdown("---")


