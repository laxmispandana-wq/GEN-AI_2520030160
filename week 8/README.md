# Week 8 – Generative AI Programming Practical

## Implement Scaled Dot-Product Attention and Multi-Head Attention Using PyTorch

## Aim
To implement Scaled Dot-Product Attention and Multi-Head Attention from scratch using PyTorch.

## Technologies Used
- Python
- PyTorch
- Math module

## Project Structure

```text
week-8/
│
├── main.py
├── requirements.txt
└── README.md
```

## 1. Scaled Dot-Product Attention

Scaled Dot-Product Attention calculates attention scores between Query (Q) and Key (K), scales the scores, applies softmax, and multiplies them with Value (V) to produce the attention output.

### Formula

Attention(Q, K, V) = softmax(QKᵀ / √dₖ) V

### Steps
1. Calculate the dot product between Query and Key.
2. Scale the scores by the square root of the key dimension.
3. Apply a causal mask if required.
4. Apply Softmax to obtain attention weights.
5. Multiply the attention weights with Value.
6. Return the attention output and weights.

## 2. Multi-Head Attention

Multi-Head Attention allows the model to focus on different parts of the input simultaneously using multiple attention heads.

### Steps
1. Generate Query, Key, and Value using linear layers.
2. Split the embeddings into multiple attention heads.
3. Apply Scaled Dot-Product Attention to each head.
4. Combine the attention heads.
5. Apply the final linear projection.
6. Return the output and attention weights.

## Requirements

Install the required dependency:

```bash
pip install -r requirements.txt
```

### requirements.txt

```text
torch
```

## How to Run

Run the following command in the terminal:

```bash
python main.py
```

## Expected Output

The program displays:

- Query, Key, and Value tensor shapes
- Attention weights
- Scaled Dot-Product Attention output
- Multi-Head Attention input shape
- Number of attention heads
- Multi-Head Attention output
- Final output shape

### Expected Tensor Shapes

| Component | Shape |
|---|---|
| Query (Q) | `(1, 3, 4)` |
| Key (K) | `(1, 3, 4)` |
| Value (V) | `(1, 3, 4)` |
| Scaled Attention Output | `(1, 3, 4)` |
| Multi-Head Input | `(1, 3, 8)` |
| Attention Weights | `(1, 2, 3, 3)` |
| Multi-Head Output | `(1, 3, 8)` |

*Note: Numerical values may vary between executions because random tensors are used.*

## Learning Outcomes

- Understand the concept of attention mechanisms.
- Implement Scaled Dot-Product Attention using PyTorch.
- Understand Query, Key, and Value tensors.
- Implement Multi-Head Attention using linear layers.
- Learn how attention heads are split and combined.
- Understand tensor dimensions and shapes in attention mechanisms.

## Conclusion

Scaled Dot-Product Attention and Multi-Head Attention were successfully implemented using PyTorch. The practical demonstrates how attention weights are calculated and how multiple attention heads process input representations to generate the final output.
