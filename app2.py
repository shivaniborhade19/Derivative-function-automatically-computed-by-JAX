# Simple JAX Project: Automatic Differentiation

import jax

print("--- Simple JAX Project: Automatic Differentiation ---")
print("""\nThis example demonstrates how JAX can automatically compute the
      derivative of a function.""")


# Define a simple quadratic function: f(x) = x^2 + 2x + 1
def my_function(x):
    """A simple quadratic function."""
    return x**2 + 2 * x + 1


print("\nOriginal function defined: f(x) = x^2 + 2x + 1")

# Use jax.grad to get the derivative function
derivative_function = jax.grad(my_function)

print("Derivative function automatically computed by JAX: f'(x)")

# Test at a specific point
test_point = 3.0
original_value = my_function(test_point)
print(f"\nValue of f({test_point}) = {original_value}")

derivative_value = derivative_function(test_point)
print(f"Value of f'({test_point}) = {derivative_value}")

# Demonstrate JIT compilation
jit_my_function = jax.jit(my_function)
jit_derivative_function = jax.jit(derivative_function)

print("""\n--- Demonstrating JIT Compilation
      (for performance in larger computations) ---""")

jit_original_value = jit_my_function(test_point)
jit_derivative_value = jit_derivative_function(test_point)

print(f"Value of JIT-compiled f({test_point}) = {jit_original_value}")
print(f"Value of JIT-compiled f'({test_point}) = {jit_derivative_value}")

print("""\nNotice the results are the same, but the JIT version is optimized
      for speed.""")

print("\n--- Project Complete ---")
