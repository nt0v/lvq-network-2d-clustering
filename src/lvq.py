"""
About Me:
- Fullname: Ntovonis Panagiotis
- Email: panag.ntov@gmail.com

Learning Vector Quantization (LVQ) Implementation for Data Clustering.

Problem Description:
    This program implements the LVQ algorithm for unsupervised learning and 
    data clustering. The goal is to partition a set of d-dimensional 
    data points into M distinct clusters by optimizing a set of prototype 
    vectors (neurons).

    Based on the competitive learning interpretation of LVQ:
    - The algorithm initializes M centers (neurons) w_i.
    - For each input sample x^n, it identifies the "Winner Neuron" (m) 
      which has the minimum Euclidean distance d(x^n, w_m).
    - The weights of the winner neuron are iteratively updated to move 
      closer to the input sample: w_mj(τ+1) = w_mj(τ) + η(x_nj - w_mj).
    - The remaining neurons (i ≠ m) remain unchanged: w_ij(τ+1) = w_ij(τ).

Learning Process:
    - The training process continues through multiple epochs (t).
    - Convergence is achieved when the quantization error (total distance 
      between points and their respective winner neurons) stabilizes or 
      when the maximum number of epochs is reached.

Limitations:
    The algorithm is sensitive to the initial positions of the neurons and 
    the learning rate (η). A learning rate that is too high might prevent 
    stability, while a very low rate might lead to slow convergence or 
    trapping in local minima.
"""

import numpy as np
import matplotlib.pyplot as plt

class LVQClusterer:
    def __init__(self, n_clusters=8, learning_rate=0.01, max_epochs=100):
        self.n_clusters = n_clusters
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.neurons = np.random.uniform(0, 3, size=(self.n_clusters, 2))
        self.labels = None

    def fit(self, X):     
        previous_error = None
        self.labels = np.zeros(len(X), dtype=int)
        
        for epoch in range(self.max_epochs):
            errors = np.zeros(self.n_clusters)
            
            for idx, point in enumerate(X):
                distances = np.linalg.norm(point - self.neurons, axis=1)
                winner_neuron = np.argmin(distances)
                min_distance = distances[winner_neuron]
                
                self.neurons[winner_neuron] += self.learning_rate * (point - self.neurons[winner_neuron])
                
                self.labels[idx] = winner_neuron
                errors[winner_neuron] += min_distance
            
            total_error = np.sum(errors)
            print(f'Epoch {epoch}: Error {total_error:.4f}')
            
            if previous_error == total_error:
                print(f"Network converged at epoch {epoch}.")
                break
            previous_error = total_error