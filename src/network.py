"""A small neural network written with numpy.

inputs (4) -> hidden layer (tanh) -> 1 output (sigmoid): flap if output > 0.5

The GA does not use backpropagation. Each bird's "genome" is simply all of its
network's weights flattened into one vector; the GA evolves these vectors.
With hidden=0 the network is a single perceptron (inputs straight to output).
"""
import numpy as np

from game import N_INPUTS


def n_weights(hidden):
    if hidden == 0:
        return N_INPUTS + 1
    return N_INPUTS * hidden + hidden + hidden + 1


def unpack(genomes, hidden):
    """Split a (population, n_weights) matrix into per-bird weight matrices."""
    p = genomes.shape[0]
    if hidden == 0:
        return genomes[:, :N_INPUTS].reshape(p, N_INPUTS, 1), genomes[:, N_INPUTS:]
    i = 0
    w1 = genomes[:, i:i + N_INPUTS * hidden].reshape(p, N_INPUTS, hidden); i += N_INPUTS * hidden
    b1 = genomes[:, i:i + hidden]; i += hidden
    w2 = genomes[:, i:i + hidden].reshape(p, hidden, 1); i += hidden
    b2 = genomes[:, i:i + 1]
    return w1, b1, w2, b2


def make_policy(genomes, hidden):
    """Returns policy(inputs, idx) -> flap decisions for birds idx."""
    parts = unpack(genomes, hidden)

    def policy(x, idx):
        if hidden == 0:
            w, b = parts
            out = np.einsum("pi,pio->po", x, w[idx]) + b[idx]
        else:
            w1, b1, w2, b2 = parts
            h = np.tanh(np.einsum("pi,pih->ph", x, w1[idx]) + b1[idx])
            out = np.einsum("ph,pho->po", h, w2[idx]) + b2[idx]
        return out[:, 0] > 0  # sigmoid(out) > 0.5  <=>  out > 0

    return policy
