# 🚀 Simple JAX Project: Automatic Differentiation

This project demonstrates **how to use [JAX](https://github.com/google/jax)** for:
- Automatic Differentiation
- JIT Compilation for performance optimization

It uses a simple quadratic function to show how JAX can compute derivatives automatically and run optimized compiled versions of functions.

---

## 📜 Project Description

We define a quadratic function:

f(x) = x² + 2x + 1


The derivative is:

f'(x) = 2x + 2

JAX’s `grad()` function automatically computes the derivative, and `jit()` speeds up computation by compiling it to optimized machine code.

---

## 📂 Files in This Project
- **`app2.py`** → Main Python script demonstrating the example.
- **`README.md`** → This documentation.

---

## 🛠 Requirements

Before running the script, install JAX:

```bash
pip install jax jaxlib
```
## ▶ How to Run

1.Clone this repository:
```bash
git clone https://github.com/shivaniborhade19/Derivative-function-automatically-computed-by-JAX.git
cd Derivative-function-automatically-computed-by-JAX
```
2.Run the script:
```bash
Python app2.py
```
