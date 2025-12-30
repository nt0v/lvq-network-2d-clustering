import sys
import numpy as np
from src.utils import read_data
from src.lvq import LVQClusterer
from src.visualize import plot_clusters

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"[ERROR] Usage: python main.py <path_to_data_file> <n_clusters>")
        sys.exit(1)

    np.random.seed(0)

    filename = sys.argv[1]
    
    print(f"Loading data from {filename}...")
    try:
        X = read_data(filename)
    except Exception as e:
        print(f"[ERROR] Could not read file: {e}")
        sys.exit(1)

    try:
        n_clusters = int(sys.argv[2])
    except ValueError:
        print(f"[ERROR] Usage: <n_clusters> must be an integer")
        sys.exit(1)
    learning_rate = 0.01
    max_epochs = 100

    model = LVQClusterer(n_clusters=n_clusters, learning_rate=learning_rate, max_epochs=max_epochs)

    print("\nStarting LVQ training...")
    
    model.fit(X)

    print(f"\nTraining Finished")
    print(f"-Clusters identified: {n_clusters}")
    print(f"-Final Neurons positions:")
    for i in range(len(model.neurons)):
        print(f"Centroid {i+1}: X1 = {model.neurons[i][0]}, X2 = {model.neurons[i][1]}")

    print("\nVisualizing results...")
    plot_clusters(X, model)