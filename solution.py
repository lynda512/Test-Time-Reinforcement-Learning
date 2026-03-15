import numpy as np
import random
import re
from collections import Counter

"""
Simple Word2Vec (Skip-Gram with Negative Sampling)
Implemented in pure NumPy.

Focus: implementing the optimization loop manually
(forward pass, loss, gradients, parameter updates).
"""

stop_words = [
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "was", "are", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can", "need",
    "dare", "ought", "used", "it", "its", "this", "that", "these", "those",
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
    "your", "yours", "yourself", "yourselves", "he", "him", "his", "himself",
    "she", "her", "hers", "herself", "they", "them", "their", "theirs",
    "themselves", "what", "which", "who", "whom", "when", "where", "why",
    "how", "all", "each", "every", "both", "few", "more", "most", "other",
    "some", "such", "no", "not", "only", "same", "so", "than", "too",
    "very", "just", "about", "above", "after", "before", "between", "into",
    "through", "during", "up", "down", "out", "off", "over", "under",
    "again", "then", "once", "here", "there", "any", "also", "as", "while"
]

# text preprocessing


def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text= text.split()
    tokens = [w for w in text if w not in stop_words]
    return tokens


# corpus: Wikipedia extracts (Forest, Deforestation, Ecosystem)

text = """
A forest is an ecosystem characterized by a dense community of trees.
Forests are the largest terrestrial ecosystems of Earth by area and are
found around the globe. Using the definition of the United Nations' Food
and Agriculture Organization, forests covered approximately 31 percent of
the world's land area in 2020. Forests account for 75 percent of the gross
primary production of the Earth's biosphere and contain 80 percent of the
Earth's plant biomass. Forests form distinctly different biomes at
different latitudes and elevations, including boreal forests, tropical
forests, and temperate forests. Deforestation threatens many forest
ecosystems, occurring when humans remove trees by cutting or burning for
timber or to make way for farming. Although there are many definitions of
forest used around the world, a forest is usually defined by the presence
of trees and canopy cover.

Deforestation is the removal of a forest or stand of trees from land which
is then converted to a non-forest use. Examples of deforestation include
conversion of forestland to farms, ranches, or urban use. Deforestation
can result in damage to the quality of the land, and it can impact the
global carbon cycle, contributing to climate change. Forests are cleared
at alarming rates in some regions, particularly in tropical rainforests
where biodiversity is extremely high. Efforts to reduce deforestation
include sustainable forestry, reforestation, and afforestation programs.

An ecosystem is a community of living organisms in conjunction with the
nonliving components of their environment, interacting as a system. These
biotic and abiotic components are linked together through nutrient cycles
and energy flows. Ecosystems can be of any size but usually encompass a
specific, limited space. They provide essential services including
production of oxygen, decomposition of waste, soil formation, water
purification, and climate regulation. Forest ecosystems are among the
largest and most complex on Earth, supporting a wide diversity of life.
"""

tokens = tokenize(text)



# build vocabulary


counts = Counter(tokens)

word_to_id = {w: i for i, w in enumerate(counts.keys())}
id_to_word = {i: w for w, i in word_to_id.items()}

corpus = np.array([word_to_id[w] for w in tokens])

V = len(word_to_id)



# hyperparameters


EMBED_DIM = 50
WINDOW = 2
NEG_SAMPLES = 5
EPOCHS = 20

LR_START = 0.025
LR_MIN = 0.0001



# initialize embeddings


rng = np.random.default_rng(0)

# center word embeddings
U = rng.normal(0, 0.01, (V, EMBED_DIM))

# context embeddings
V_ctx = np.zeros((V, EMBED_DIM))



# negative sampling distribution
# P(w) ∝ f(w)^0.75


freqs = np.array([counts[id_to_word[i]] for i in range(V)], dtype=float)

neg_dist = freqs ** 0.75
neg_dist /= neg_dist.sum()

# negative sampling table 

NEG_TABLE_SIZE = 100000

neg_table = np.random.choice(
    np.arange(V),
    size=NEG_TABLE_SIZE,
    p=neg_dist
)

neg_index = 0



vocab_ids = list(range(V))


def sample_negatives(k, exclude):

    global neg_index

    negs = []

    while len(negs) < k:

        w = neg_table[neg_index % NEG_TABLE_SIZE]
        neg_index += 1

        if w not in exclude:
            negs.append(int(w))

    return negs





# helpers


def sigmoid(x):
    x = np.clip(x, -15, 15)
    return 1.0 / (1.0 + np.exp(-x))



# training step


def train_step(center_id, context_id, negatives, lr):

    u = U[center_id]
    v_pos = V_ctx[context_id]
    v_neg = V_ctx[negatives]

    # positive pair
    s_pos = np.dot(u, v_pos)
    p = sigmoid(s_pos)

    # negative pairs
    s_neg = v_neg @ u
    q = sigmoid(s_neg)

    # loss(just for monitoring, not used in gradients)
    loss = -np.log(p + 1e-9) - np.sum(np.log(1 - q + 1e-9))

    # gradients
    err_pos = p - 1
    err_neg = q

    grad_u = err_pos * v_pos + err_neg @ v_neg
    grad_v_pos = err_pos * u
    grad_v_neg = err_neg[:, None] * u

    # SGD updates
    U[center_id] -= lr * grad_u
    V_ctx[context_id] -= lr * grad_v_pos
    V_ctx[negatives] -= lr * grad_v_neg

    return loss



# training loop


for epoch in range(EPOCHS):

    progress = epoch / EPOCHS
    lr = max(LR_START * (1 - progress), LR_MIN)

    total_loss = 0
    pairs = 0

    for i, center in enumerate(corpus):

        # variable window size (word2vec uses a random window size for each word)
        w = random.randint(1, WINDOW)

        left = max(0, i - w)
        right = min(len(corpus), i + w + 1)

        for j in range(left, right):

            if j == i:
                continue

            context = corpus[j]

            negatives = sample_negatives(
                NEG_SAMPLES,
                {center, context}
            )

            loss = train_step(center, context, negatives, lr)

            total_loss += loss
            pairs += 1

    avg_loss = total_loss / max(pairs, 1)
    print(f"epoch {epoch+1} | lr {lr:.5f} | avg loss {avg_loss:.4f}")



# inspecting embeddings


# combining center + context embeddings
E = U + V_ctx

norms = np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
E_norm = E / norms


def most_similar(word, top_k=5):

    if word not in word_to_id:
        print("word not in vocab")
        return

    wid = word_to_id[word]

    sims = E_norm @ E_norm[wid]
    sims[wid] = -1

    best = np.argsort(sims)[::-1][:top_k]

    print(f"\nMost similar to '{word}':")

    for i in best:
        print(f"{id_to_word[i]:<10} {sims[i]:.3f}")


# example 
most_similar("forest")
most_similar("deforestation")
most_similar("ecosystem")

