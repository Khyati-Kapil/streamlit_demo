import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification, make_moons, make_circles
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from matplotlib.colors import ListedColormap

st.set_page_config(layout="wide")
st.title("🌳 Decision Tree Visualizer")

# ---------------- SIDEBAR ----------------
st.sidebar.header("Controls")

dataset_name = st.sidebar.selectbox(
    "Select Dataset",
    ["Linear", "Moons", "Circles"]
)

max_depth = st.sidebar.slider("Max Depth", 1, 10, 3)
min_samples = st.sidebar.slider("Min Samples Split", 2, 20, 2)
criterion = st.sidebar.selectbox("Impurity Measure", ["gini", "entropy"])
noise = st.sidebar.slider("Noise", 0.0, 0.5, 0.1)

# ---------------- DATASET ----------------
def get_dataset(name, noise):
    if name == "Linear":
        X, y = make_classification(n_features=2, n_redundant=0,
                                   n_clusters_per_class=1, noise=noise, random_state=42)
    elif name == "Moons":
        X, y = make_moons(noise=noise, random_state=42)
    else:
        X, y = make_circles(noise=noise, factor=0.5, random_state=42)
    return X, y

X, y = get_dataset(dataset_name, noise)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# ---------------- MODEL ----------------
model = DecisionTreeClassifier(
    max_depth=max_depth,
    min_samples_split=min_samples,
    criterion=criterion,
    random_state=42
)

model.fit(X_train, y_train)

# ---------------- DECISION BOUNDARY ----------------
def plot_decision_boundary(X, y, model):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA'])
    cmap_bold = ListedColormap(['#FF0000', '#00FF00'])

    plt.contourf(xx, yy, Z, cmap=cmap_light, alpha=0.5)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap_bold, edgecolor='k')

    plt.title("Decision Boundary")
    st.pyplot(plt.gcf())
    plt.clf()

# ---------------- IMPURITY FUNCTIONS ----------------
def gini(y):
    classes, counts = np.unique(y, return_counts=True)
    probs = counts / counts.sum()
    return 1 - np.sum(probs ** 2)

def entropy(y):
    classes, counts = np.unique(y, return_counts=True)
    probs = counts / counts.sum()
    return -np.sum(probs * np.log2(probs + 1e-9))

# ---------------- TABS ----------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Data & Splits",
    "📉 Impurity",
    "🎯 Best Split",
    "🌳 Tree",
    "🔍 Prediction Path"
])

# ---------------- TAB 1 ----------------
with tab1:
    st.subheader("Data & Decision Boundary")
    st.write("Observe how the tree splits the space into regions.")
    plot_decision_boundary(X, y, model)

# ---------------- TAB 2 ----------------
with tab2:
    st.subheader("Impurity Measures")

    g = gini(y)
    e = entropy(y)

    st.write(f"Gini Impurity: {g:.4f}")
    st.write(f"Entropy: {e:.4f}")

    classes, counts = np.unique(y, return_counts=True)
    st.bar_chart(counts)

# ---------------- TAB 3 ----------------
with tab3:
    st.subheader("Best Split Demonstration")

    feature = 0
    thresholds = np.unique(X[:, feature])

    gains = []

    for t in thresholds:
        left = y[X[:, feature] <= t]
        right = y[X[:, feature] > t]

        if len(left) == 0 or len(right) == 0:
            continue

        gain = gini(y) - (
            len(left)/len(y)*gini(left) +
            len(right)/len(y)*gini(right)
        )

        gains.append((t, gain))

    gains = sorted(gains, key=lambda x: x[1], reverse=True)

    best_t, best_gain = gains[0]

    st.write(f"Best Threshold: {best_t:.2f}")
    st.write(f"Information Gain: {best_gain:.4f}")

    fig, ax = plt.subplots()
    ax.scatter(X[:, 0], X[:, 1], c=y)
    ax.axvline(best_t, color='red', linewidth=2)
    ax.set_title("Best Split (Feature 0)")
    st.pyplot(fig)

# ---------------- TAB 4 ----------------
with tab4:
    st.subheader("Tree Structure")

    fig, ax = plt.subplots(figsize=(12, 6))
    plot_tree(model, filled=True, feature_names=["X1", "X2"], ax=ax)
    st.pyplot(fig)

# ---------------- TAB 5 ----------------
with tab5:
    st.subheader("Prediction Path")

    x_input = st.slider("X1", float(X[:,0].min()), float(X[:,0].max()), 0.0)
    y_input = st.slider("X2", float(X[:,1].min()), float(X[:,1].max()), 0.0)

    point = np.array([[x_input, y_input]])
    pred = model.predict(point)[0]

    st.write(f"Prediction: Class {pred}")

    fig, ax = plt.subplots()
    ax.scatter(X[:, 0], X[:, 1], c=y)
    ax.scatter(x_input, y_input, c='blue', s=200, marker='X')
    ax.set_title("Selected Point")
    st.pyplot(fig)

# ---------------- ACCURACY ----------------
st.sidebar.markdown("---")
train_acc = model.score(X_train, y_train)
test_acc = model.score(X_test, y_test)

st.sidebar.write(f"Train Accuracy: {train_acc:.2f}")
st.sidebar.write(f"Test Accuracy: {test_acc:.2f}")