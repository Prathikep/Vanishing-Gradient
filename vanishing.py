import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.title("Vanishing Gradient Demo - Sigmoid Activation")

st.write("""
### 🔍 Objective
This interface demonstrates how the **sigmoid activation function** causes
**vanishing gradients** for large positive or negative inputs.
""")

# Slider to adjust input range
x_min = st.slider("Minimum X Value", -20.0, 0.0, -6.0)
x_max = st.slider("Maximum X Value", 0.0, 20.0, 6.0)

# Generate values
x = np.linspace(x_min, x_max, 400)
sigmoid = 1 / (1 + np.exp(-x))
gradient = sigmoid * (1 - sigmoid)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))

# Sigmoid plot
ax[0].plot(x, sigmoid)
ax[0].set_title("Sigmoid Activation Function")
ax[0].set_xlabel("Input (x)")
ax[0].set_ylabel("σ(x)")

# Gradient plot
ax[1].plot(x, gradient)
ax[1].set_title("Gradient of Sigmoid (σ'(x))")
ax[1].set_xlabel("Input (x)")
ax[1].set_ylabel("Gradient")

st.pyplot(fig)

# Test input value
test_x = st.slider("Test an Input Value", -20.0, 20.0, 0.0)
test_sigmoid = 1 / (1 + np.exp(-test_x))
test_grad = test_sigmoid * (1 - test_sigmoid)

st.write(f"**Input x = {test_x}**")
st.write(f"**Sigmoid(x) = {test_sigmoid:.6f}**")
st.write(f"**Gradient = σ'(x) = {test_grad:.6f}**")

if abs(test_grad) < 0.01:
    st.error("⚠ Vanishing Gradient Detected! Learning will be extremely slow here.")
else:
    st.success("Gradient is healthy here. No vanishing issue.")
