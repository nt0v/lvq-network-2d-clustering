import numpy as np
import sys

def read_data(filename):
    """
    Reads dataset using NumPy for efficient storage and processing.
    Returns:
        X (np.ndarray): Matrix of shape (N, 2) for features.
    """
    try:
        raw_data = np.loadtxt(filename)
        if raw_data.shape[1] != 2:
            print(f"[ERROR] Expected 2 columns, found {raw_data.shape[1]}")
            sys.exit(1)
        points = raw_data[:, :2]
        return points
    except FileNotFoundError:
        print(f"[ERROR] File '{filename}' not found.")
        sys.exit(1)
    except ValueError as e:
        print(f"[ERROR] Could not parse data: {e}")
        sys.exit(1)