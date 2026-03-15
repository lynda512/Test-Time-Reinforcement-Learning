

# Word2Vec (Skip-Gram with Negative Sampling) – NumPy Implementation



This task implements **Word2Vec Skip-Gram with Negative Sampling (SGNS)** in **pure NumPy**, without any ML frameworks.

It demonstrates the **core training loop**: forward pass, loss computation, gradient calculation, and SGD updates.

The model is trained on a small **Wikipedia-style corpus** about forests, deforestation, and ecosystems.



## Implementation Highlights

* **Skip-gram with negative sampling** 
* **Manual gradient updates** using NumPy (no PyTorch/TensorFlow)
* **Variable context window** and negative sampling table for efficiency
* **Loss computed** for monitoring training progress
* **Center + context embeddings combined** for evaluation

> Note: Some choices (embedding size, stopword removal, small corpus) are for ** fast demonstration**.



## Hyperparameters

| Parameter     | Value  | Notes                                              |
| ---- | ------ | -------------------------------------------------- |
| `EMBED_DIM`   | 50     | Smaller than typical (100–300) for faster training |
| `WINDOW`      | 2      | Context words around center word                   |
| `NEG_SAMPLES` | 5      | Number of negative samples per positive pair       |
| `EPOCHS`      | 20     | Number of passes over corpus                       |
| `LR_START`    | 0.025  | Initial learning rate                              |
| `LR_MIN`      | 0.0001 | Minimum learning rate                              |



## Usage

1. Install NumPy:

```bash
pip install numpy
```

2. Run the script:

```bash
python word2vec_numpy.py
```

3. Check nearest neighbors for example words:

```python
most_similar("forest")
most_similar("deforestation")
most_similar("ecosystem")
```



## References

* Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. [arXiv:1301.3781](https://arxiv.org/abs/1301.3781)


