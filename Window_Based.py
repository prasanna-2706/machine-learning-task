from collections import defaultdict
import numpy as np

# Example corpus
corpus = "I love natural language processing and I love machine learning"
words = corpus.lower().split()

# Vocabulary
vocab = list(set(words))
vocab_index = {word: i for i, word in enumerate(vocab)}

# Window size
window_size = 2

# Initialize co-occurrence matrix
co_matrix = np.zeros((len(vocab), len(vocab)), dtype=int)

# Build co-occurrence matrix
for idx, word in enumerate(words):
    target_idx = vocab_index[word]
    start = max(0, idx - window_size)
    end = min(len(words), idx + window_size + 1)
    
    for i in range(start, end):
        if i != idx:
            context_word = words[i]
            context_idx = vocab_index[context_word]
            co_matrix[target_idx][context_idx] += 1

# Display results
print("Vocabulary:", vocab)
print("Co-occurrence Matrix:\n", co_matrix)
