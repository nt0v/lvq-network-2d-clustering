# LVQ Network: Data Clustering

Learning Vector Quantization (LVQ) implementation for unsupervised data clustering in Python. Built from scratch to demonstrate competitive learning mechanisms in neural networks.

--- 

## Problem Description

This program solves the problem of partitioning a set of data points into M distinct clusters by optimizing prototype vectors (neurons).

Based on the competitive learning architecture of LVQ:
* The algorithm initializes **M** centers (neurons) **w**.
* For each input sample, it identifies the **'Winner Neuron'** with the minimum Euclidean distance.
* Only the winner's weights are adjusted to move closer to the input sample.
* The goal is to minimize the total Quantization Error across the dataset.

--- 

## Dataset

The repository includes the `points.txt` file, which contains **1,500 2D data points**. These points are organized into **5 distinct clusters** with some overlap, providing an ideal test case for evaluating the network's ability to converge and correctly identify cluster centers.
<p align="center">
  <img src="img/points_visualization.png" alt="Perceptron Training Animation" width="600">
</p>

--- 

## Getting Started

### 1. Prerequisites
Make sure you have `numpy` and `matplotlib` installed:

```bash
pip install numpy matplotlib
```

### 2. Running the Program
The main script takes the path to a dataset file and the number of clusters as arguments:

```bash
python main.py points_clusters.txt 5
```

--- 

## Author

**Ntovonis Panagiotis**
* Email: panag.ntov@gmail.com
* GitHub: [nt0v](https://github.com/nt0v)
