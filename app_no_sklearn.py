import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Decision Tree Visualizer (No Sklearn)", layout="wide")

st.title("🌳 Decision Tree Learning Visualizer - Pure NumPy Version")
st.markdown("**Educational DT demo without sklearn (works immediately).** Explore splits, impurity, tree logic.")

# Custom dataset generation (no sklearn)
def generate_dataset(choice='moons', n_samples=200, noise=0.05):
    np.random.seed(42)
    if choice == 'moons':
        # Simple moons-like data
        X1 = np.random.normal(-1, 0.5, (n_samples//2, 2)) 
        X1[:,1] += (X1[:,0]**2 + 0.3)
        X2 = np.random.normal(1, 0.5, (n_samples//2, 2))
        X2[:,1] -= (X2[:,0]**2 + 0.3)
        X = np.vstack([X1, X2])
        y = np.array([0]*(n_samples//2) + [1]*(n_samples//2))
    else:
        # Blobs
        centers = np.array([[-2,2], [2,-2], [0,0]])
        y = np.repeat([0,1,2], n_samples//3)
        X = np.array([centers[y[i]] + np.random.normal(0, 0.4, 2) for i in range(n_samples)])
    X += np.random.normal(0, noise, X.shape)
    return X, y

# Impurity functions
def gini(y):
    if len(y) == 0: return 0
    p = np.bincount(y) / len(y)
    return 1 - np.sum(p**2)

def entropy(y):
    if len(y) == 0: return 0
    p = np.bincount(y) / len(y)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))

# Simple manual tree (depth 2 for demo)
class SimpleTree:
    def __init__(self, X, y, max_depth=2):
        self.X = X
        self.y = y
        self.max_depth = max_depth
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.is_leaf = len(np.unique(y)) == 1 or max_depth == 0
        if not self.is_leaf:
            self._split()
    
    def _split(self):
        best_gain = -1
        best_f, best_t = 0, 0
        for f in [0,1]:
            thresholds = np.sort(np.unique(self.X[:,f]))
            for t in thresholds:
                left_mask = self.X[:,f] <= t
                right_mask = ~left_mask
                if np.sum(left_mask) < 2 or np.sum(right_mask) < 2: continue
                gain = gini(self.y) - (np.sum(left_mask)/len(self.y)*gini(self.y[left_mask]) + 
                                      np.sum(right_mask)/len(self.y)*gini(self.y[right_mask]))
                if gain > best_gain:
                    best_gain, best_f, best_t = gain, f, t
        self.feature, self.threshold, self.gain = best_f, best_t, best_gain
        left_mask = self.X[:,best_f] <= best_t
        self.left = SimpleTree(self.X[left_mask], self.y[left_mask], self.max_depth-1)
        self.right = SimpleTree(self.X[~left_mask], self.y[~left_mask], self.max_depth-1)

    def predict(self, x):
        if self.is_leaf:
            return np.argmax(np.bincount(self.y))
        if x[self.feature] <= self.threshold:
            return self.left.predict(x)
        return self.right.predict(x)

# UI
st.sidebar.header("Controls")
dataset = st.sidebar.selectbox("Dataset", ["moons", "blobs"])
max_depth = st.sidebar.slider("Tree Depth", 1, 4, 2)
noise_level = st.sidebar.slider("Noise", 0.0, 0.2, 0.05)
criterion_display = st.sidebar.selectbox("Show", ["Gini", "Entropy"])

X, y = generate_dataset(dataset, noise=noise_level)
tree = SimpleTree(X, y, max_depth)

tab1, tab2, tab3, tab4 = st.tabs(["Data & Splits", "Impurity", "Tree Path", "Predictions"])

with tab1:
    fig = px.scatter(x=X[:,0], y=X[:,1], color=y, title="Dataset + Root Split")
    # Root split line
    f = tree.feature
    t = tree.threshold
    if f == 0:
        fig.add_vline(x=t, line_dash="dash", line_color="red", annotation_text="Root Split")
    else:
        fig.add_hline(y=t, line_dash="dash", line_color="red", annotation_text="Root Split")
    st.plotly_chart(fig)

with tab2:
    st.metric("Root Gini", f"{tree.gain:.3f}", f"{gini(y):.3f}")
    imp_func = gini if criterion_display == "Gini" else entropy
    left_imp = imp_func(tree.left.y)
    right_imp = imp_func(tree.right.y)
    col1, col2 = st.columns(2)
    col1.metric("Left Impurity", f"{left_imp:.3f}")
    col2.metric("Right Impurity", f"{right_imp:.3f}")

with tab3:
    st.subheader("Tree Structure (Text)")
    def print_tree(node, depth=0):
        indent = "  " * depth
        if node.is_leaf:
            st.write(f"{indent}Leaf: majority {np.argmax(np.bincount(node.y))}")
        else:
            st.write(f"{indent}Feature {node.feature} <= {node.threshold:.2f} (gain: {node.gain:.3f})")
            print_tree(node.left, depth+1)
            print_tree(node.right, depth+1)
    print_tree(tree)

with tab4:
    col1, col2 = st.columns(2)
    with col1:
        px = st.number_input("Test X", -4.0, 4.0, 0.0)
    with col2:
        py = st.number_input("Test Y", -4.0, 4.0, 0.0)
    pred = tree.predict(np.array([px, py]))
    st.metric("Prediction", int(pred), help="Follows splits from root to leaf")
    st.balloons()


