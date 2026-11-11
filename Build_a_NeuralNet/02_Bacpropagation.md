
## Backpropagation: Single Neuron with Sigmoid Activation and MSE Loss

### 1. Forward Pass

Calculate the weighted sum:

$$
z = \mathbf{w} \cdot \mathbf{x} + b
$$

Apply the sigmoid activation function:

$$
\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

### 2. Loss Calculation

Using Mean Squared Error (MSE) for a single data point:

$$
L = \frac{1}{2}(\hat{y} - y)^2
$$

### 3. Backward Pass (Gradients)

**Gradient with respect to each weight:**

$$
\frac{\partial L}{\partial w_i}
=
(\hat{y} - y) \cdot \hat{y}(1-\hat{y}) \cdot x_i
$$

**Gradient with respect to bias:**

$$
\frac{\partial L}{\partial b}
=
(\hat{y} - y) \cdot \hat{y}(1-\hat{y})
$$

### 4. Implementation Task

Implement `backward()` which returns a tuple containing:
- Weight gradients as a 1D NumPy array.
- Bias gradient as a float.

**Inputs:**
- `x` – A 1D NumPy array of input values.
- `w` – A 1D NumPy array of weights.
- `b` – A scalar bias.
- `y_true` – The true target value (scalar).

**Output:**

A tuple `(dL_dw, dL_db)` where:
- `dL_dw` is a 1D array of weight gradients.
- `dL_db` is a float.

**Note:** Round all values to 5 decimal places.

### 5. Example 1

**Input:**

```python
x = [1.0, 2.0]
w = [0.5, 0.5]
b = 0.0
y_true = 1.0
```

**Output:**

```python
([-0.02721, -0.05442], -0.02721)
```

### 6. Explanation

**Step 1: Forward pass**

$$
z = (0.5 \times 1.0) + (0.5 \times 2.0) + 0.0 = 1.5
$$

$$
\hat{y} = \sigma(1.5) = 0.81757
$$

**Step 2: Calculate the error**

$$
\hat{y} - y = 0.81757 - 1.0 = -0.18243
$$

**Step 3: Calculate the sigmoid derivative**

$$
\sigma'(z) = \hat{y}(1-\hat{y})
$$

$$
= 0.81757 \times (1-0.81757) = 0.14914
$$

**Step 4: Calculate the error gradient ($\delta$)**

$$
\delta = (\hat{y}-y) \cdot \sigma'(z)
$$

$$
= -0.18243 \times 0.14914 = -0.02721
$$

**Step 5: Calculate individual weight gradients**

$$
\frac{\partial L}{\partial w_1} = \delta \cdot x_1
= -0.02721 \times 1.0 = -0.02721
$$

$$
\frac{\partial L}{\partial w_2} = \delta \cdot x_2
= -0.02721 \times 2.0 = -0.05442
$$

**Step 6: Calculate the bias gradient**

$$
\frac{\partial L}{\partial b} = \delta = -0.02721
$$

**Final Result:**

```python
([-0.02721, -0.05442], -0.02721)
```



## Backpropagation: Understanding the Chain Rule

### 1. What is Backpropagation?

**Backpropagation** is the algorithm that makes neural networks learn.

It works by computing how much each weight contributed to the error (loss), then adjusting the weights to reduce that error.

### 2. The Key Insight: Chain Rule

The key insight behind backpropagation is the **chain rule**.

To find how a weight affects the loss, we multiply the local gradients along the path from the loss back to that weight.

For a single neuron with sigmoid activation and MSE loss:

### 3. Breaking Down the Gradients

**Step 1: Loss gradient**

The derivative of the MSE loss with respect to the predicted output:

$$
\frac{\partial L}{\partial \hat{y}} = \hat{y} - y
$$

**Step 2: Activation gradient**

The derivative of the sigmoid activation with respect to its input:

$$
\frac{\partial \hat{y}}{\partial z} = \hat{y}(1-\hat{y})
$$

**Step 3: Weight gradient**

The derivative of the weighted sum with respect to an individual weight:

$$
\frac{\partial z}{\partial w_i} = x_i
$$

### 4. Applying the Chain Rule

Using the chain rule, we multiply all three gradients:

$$
\frac{\partial L}{\partial w_i}
=
\frac{\partial L}{\partial \hat{y}}
\cdot
\frac{\partial \hat{y}}{\partial z}
\cdot
\frac{\partial z}{\partial w_i}
$$

Substituting the individual derivatives:

$$
\boxed{
\frac{\partial L}{\partial w_i}
=
(\hat{y}-y)
\cdot
\hat{y}(1-\hat{y})
\cdot
x_i
}
$$

This gives us the gradient of the loss with respect to each weight.

### 5. How PyTorch Implements This

This is exactly what PyTorch's `loss.backward()` does under the hood.

It automatically computes gradients by applying the chain rule throughout the computational graph, even for arbitrarily deep neural networks.

You don't have to manually derive and calculate every intermediate gradient.
