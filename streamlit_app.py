import streamlit as st
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Streamlit Demo - Decision Tree", layout="wide")

st.title("🚀 Streamlit Demo App")
st.markdown("**Pure NumPy Decision Tree Visualizer** - No sklearn dependencies")

# Main content
st.header("Complete Interactive App")
st.success("✅ Working - use `streamlit run streamlit_app.py`")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Features")
    st.markdown("""
    - Sidebar controls
    - Multiple tabs
    - Graphical tree visualization  
    - Data splits & impurity
    - Pure NumPy (no sklearn)
    """)
    
with col2:
    st.subheader("Files")
    st.info("""
    **app_complete.py** - Main DT visualizer (recommended)
    **app_no_sklearn_fixed.py** - Alternative
    **requirements.txt** - Fixed for deployment
    """)

st.markdown("---")
st.header("Live Demo")
# Simple chart
fig = px.scatter(x=np.random.randn(50), y=np.random.randn(50), title="Sample Interactive Chart")
st.plotly_chart(fig, use_container_width=True)

st.balloons()

