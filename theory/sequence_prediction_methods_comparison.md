# Sequence Prediction Methods: Comprehensive Comparison

## Information-Theoretic / Compression-Based Methods

| Method | Alphabet Size | Time Complexity (A=alphabet, D=depth, n=seq length) | Space Complexity (A=alphabet, D=depth, n=seq length) | Implementation Complexity | Data Requirements | Strong Sides | Limitations |
|--------|--------------|-----------------------------------------------------|------------------------------------------------------|--------------------------|-------------------|--------------|-------------|
| **Context Tree Weighting (CTW)** | Small (2-10) | O(D·A^D) per symbol | O(A^D) | Medium | Low (100s-1000s symbols) | Theoretically optimal (minimax regret), no hyperparameters, automatic context selection | Exponential in alphabet size and depth, only practical for small alphabets, no explicit long-range dependencies |
| **Prediction by Partial Matching (PPM)** | Medium (2-256) | O(D²) per symbol | O(n·D) where n=sequence length | Medium | Low (1000s symbols) | Excellent empirical performance, handles sparse data well, standard in compression | Requires tuning escape method, can be slow for large alphabets, memory grows with data |
| **Lempel-Ziv (LZ78)** | Any | O(log n) per symbol | O(n) dictionary size | Low | Low (1000s symbols) | Universal optimality guarantee, simple, no parameters | Slow adaptation to changes, worse on small data than PPM/CTW, dictionary can grow large |
| **Sequence Memoizer** | Small-Medium (2-100) | O(D) per symbol | O(n·D) | High | Low-Medium (100s-10000s) | Bayesian uncertainty, power-law adaptation, handles burstiness | Complex to implement, computationally intensive inference, requires MCMC or variational methods |

## Classical Statistical Methods

| Method | Alphabet Size | Time Complexity (A=alphabet, N=order, K=states, n=seq length) | Space Complexity (A=alphabet, N=order, K=states) | Implementation Complexity | Data Requirements | Strong Sides | Limitations |
|--------|--------------|---------------------------------------------------------------|--------------------------------------------------|--------------------------|-------------------|--------------|-------------|
| **N-grams + Smoothing** | Any | O(1) lookup, O(n) training | O(A^N) for N-grams | Low | Medium (1000s-100000s) | Simple, interpretable, fast prediction, well-understood | Fixed context length, exponential in N, doesn't capture long dependencies, needs smoothing tuning |
| **Variable-Order Markov (PST)** | Medium (2-256) | O(D) per symbol | O(n·D) pruned tree | Medium | Low-Medium (1000s-10000s) | Adapts context length automatically, more efficient than fixed N-grams | Requires threshold tuning, pruning heuristics affect performance, can still overfit |
| **Sparse HMMs** | Any | O(K²·n) training (K states) | O(K²·A) | Medium-High | Medium (10000s-100000s) | Models hidden structure, interpretable states, regularization prevents overfitting | Requires choosing K, EM can get stuck in local optima, assumes Markovian hidden state |
| **Bayesian N-grams** | Any | O(A^N) + sampling overhead | O(A^N) | Medium | Low-Medium (100s-10000s) | Principled uncertainty, automatic regularization, works with priors | Slower than MLE, still exponential in N, requires choosing prior hyperparameters |

## Bayesian Nonparametric Methods

| Method | Alphabet Size | Time Complexity (A=alphabet, K=topics, C=contexts, n=seq length) | Space Complexity (A=alphabet, K=topics, C=contexts, n=seq length) | Implementation Complexity | Data Requirements | Strong Sides | Limitations |
|--------|--------------|------------------------------------------------------------------|-------------------------------------------------------------------|--------------------------|-------------------|--------------|-------------|
| **Hierarchical Dirichlet Process (HDP)** | Any | O(K·n) with K topics | O(K·A·C) contexts | High | Medium (10000s+) | Shares strength across contexts, infinite capacity, Bayesian uncertainty | Complex inference (MCMC/VI), slow, requires expertise, many hyperparameters |
| **Gaussian Processes (discrete kernels)** | Small-Medium | O(n³) naive, O(n²) prediction | O(n²) | High | Low-Medium (100s-10000s) | Principled uncertainty, works with few samples, flexible kernels | Cubic scaling prohibitive for large n, requires kernel design, prediction slows with data |

## Neural Network Methods

| Method | Alphabet Size | Time Complexity (H=hidden size, n=seq length) | Space Complexity (H=hidden size, layers) | Implementation Complexity | Data Requirements | Strong Sides | Limitations |
|--------|--------------|----------------------------------------------|------------------------------------------|--------------------------|-------------------|--------------|-------------|
| **Small LSTM/GRU** | Any | O(H²·n) training (H hidden) | O(H·layers) | Low (with frameworks) | Medium-High (10000s-1000000s) | Can learn complex patterns, handles variable length, composition | Needs regularization for low data, black box, hyperparameter sensitive, requires GPU for speed |
| **Transformers (small)** | Any | O(n²·H) per layer | O(n·H·layers) | Low (with frameworks) | High (100000s-millions) | Captures long-range deps, parallelizable, state-of-art | Quadratic in sequence length, data hungry, large models, interpretability issues |
| **Pre-trained + Fine-tuning** | Any (usually text) | O(n·H) fine-tuning | O(H·layers) | Medium | Very Low (10s-100s for fine-tuning) | Transfer learning leverages huge datasets, SOTA performance | Requires relevant pre-trained model, domain shift issues, still needs some data, large memory |
| **Few-Shot Learning** | Any | O(n·H) meta-training | O(H·layers) | Very High | Low per task but needs many tasks | Designed for low data, fast adaptation | Requires meta-training dataset with many related tasks, complex to implement, research area |

## Key Insights by Use Case

### Very Small Alphabet (2-10 symbols)
**Best choices**: CTW, PPM, Sequence Memoizer
- CTW is tractable and theoretically optimal
- PPM gives best empirical performance
- Sequence Memoizer if you need uncertainty quantification

### Medium Alphabet (10-256 symbols)
**Best choices**: PPM, Variable-Order Markov, Bayesian N-grams
- PPM standard choice for compression-quality predictions
- Variable-order Markov good balance of performance and efficiency
- Bayesian N-grams if you have strong priors

### Large Alphabet (1000s+ symbols, e.g., words)
**Best choices**: N-grams with smoothing, Neural methods
- Kneser-Ney smoothed N-grams (simple baseline)
- Pre-trained transformers if available (SOTA)
- Small LSTM if you have moderate data (10k+ sequences)

### Extremely Low Data (< 1000 symbols total)
**Best choices**: CTW (if small alphabet), PPM, Bayesian methods
- CTW or PPM work out-of-box with no tuning
- Bayesian N-grams if you have informative priors
- Gaussian Processes if you can design good kernels
- Pre-trained models if domain matches

### Need Interpretability
**Best choices**: N-grams, Variable-Order Markov, HMMs
- Can inspect learned probabilities/patterns
- HMMs give interpretable hidden states
- Avoid neural methods

### Need Uncertainty Quantification
**Best choices**: All Bayesian methods, GPs
- Bayesian N-grams, HDP, Sequence Memoizer
- Gaussian Processes give principled confidence
- Neural methods give poor uncertainty (though Bayesian NNs exist)

### Streaming/Real-time Requirements
**Best choices**: PPM, LZ, Small neural networks
- PPM and LZ update incrementally
- Small RNNs can process stream efficiently
- Avoid methods requiring batch retraining

## Practical Recommendations

1. **Start simple**: Try N-grams with Kneser-Ney smoothing as a baseline - fast to implement and surprisingly strong

2. **For low data**: PPM is the gold standard - excellent performance, no hyperparameters, works out of box

3. **If you have domain knowledge**: Use Bayesian methods with informative priors, or design appropriate kernels for GPs

4. **If you have related data**: Use transfer learning with pre-trained models

5. **For production**: Consider PPM or small neural models with proper validation - avoid methods requiring MCMC

6. **For research**: Try modern methods (HDP, Sequence Memoizer, few-shot learning) if complexity is acceptable

## Complexity Notation
- **n**: sequence length
- **A**: alphabet size
- **D**: maximum context depth
- **K**: number of states/topics/hidden dimensions
- **H**: hidden layer size in neural networks
- **N**: N-gram order

## Implementation Availability
- **Easy**: N-grams, LSTM/GRU (PyTorch/TensorFlow), LZ (compression libraries)
- **Medium**: PPM (need specialized libraries or implement), HMMs (hmmlearn, pomegranate)
- **Hard**: CTW (few implementations), Sequence Memoizer (research code), HDP (research code)
- **Very Hard**: Few-shot meta-learning (research codebases only)
