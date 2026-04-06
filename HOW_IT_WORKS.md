# Decision Tree Visualizer - How It Works

## 🎯 **Overview**
Interactive educational app demonstrating Decision Tree algorithm core concepts using **pure NumPy** (no sklearn). Explore how trees learn splits, reduce impurity, grow recursively, and predict.

## 🔧 **Key Components**

### 1. **Dataset Generation**
```python
moons: Spiral patterns (non-linear separable)
blobs: Clusters around centers
```
- 200 samples, configurable noise
- Perfect for visualizing axis-aligned splits

### 2. **Gini Impurity Calculation**
```
Gini = 1 - Σ(p_i²) where p_i = class proportion
```
- Measures node "mixedness" (0 = pure)
- Split gain = parent_gini - weighted_child_ginis

### 3. **Split Selection (Core Algorithm)**
```
For each feature:
  For candidate thresholds:
    Calculate gain = parent_impurity - (left_weight*left_imp + right_weight*right_imp)
    Pick max gain split
```
- Tests percentiles (10%,20%...90%)
- Min 2 samples per child

### 4. **Recursive Tree Building**
```
TreeNode(depth, X, y):
  if pure or max_depth: return leaf
  find_best_split()
  left = TreeNode(left_data)
  right = TreeNode(right_data)
```

### 5. **Prediction Path**
```
test_point → root
while not leaf:
  if x[feature] <= threshold: go left
  else: go right
return leaf.majority_class
```

## 📊 **Streamlit Layout**
```
Sidebar: dataset/depth/noise controls
Tabs: 
  1. Data+Splits (plotly scatter + red split line)
  2. Impurity metrics (before/after numbers)
  3. Tree structure (indented text diagram)
  4. Interactive prediction (sliders → prediction)
```

## 🚀 **Usage**
```bash
streamlit run app_no_sklearn_fixed.py
```

**Change sliders → Watch splits/tree/predictions update live!**

## 🎓 **Learning Takeaways**
1. Trees make **axis-aligned splits** (rectangles)
2. **Best split maximizes impurity reduction**
3. **Deeper trees = more splits but risk overfitting**
4. **Noise makes splits unstable**
5. Prediction = **path from root to leaf majority**

**Pure Python implementation = transparent algorithm understanding!**

