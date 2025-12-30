import matplotlib.pyplot as plt

def plot_clusters(X, clusterer):
    plt.figure(figsize=(10, 8))
    
    cmap = plt.get_cmap('tab10')
    
    _ = plt.scatter(X[:, 0], X[:, 1], c=clusterer.labels, 
                          cmap=cmap, s=20, alpha=0.5, label='Data Points')
    
    plt.scatter(clusterer.neurons[:, 0], clusterer.neurons[:, 1], 
                c='black', marker='X', s=250, linewidths=2, label='Neurons (Centroids)')

    plt.title(f"LVQ Clustering: {clusterer.n_clusters} Clusters", fontsize=14)
    plt.xlabel("X1")
    plt.ylabel("X2")
    
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.show()