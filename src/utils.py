import numpy as np
from sklearn.model_selection import StratifiedKFold
import torch

def compute_confidence_interval(values):
    mean= np.mean(values)
    std= np.std(values, ddof=1)
    return mean, std

def create_folds(features, labels, n_folds=10):
    kf= StratifiedKFold(n_splits=n_folds, shuffle=False)
    return list(kf.split(features, labels))

def compute_graph_density(edge_index, num_nodes, k_graph= 0):
    if isinstance(edge_index, torch.Tensor):
        num_edges= edge_index.shape[1]
    else:
        num_edges= len(edge_index[0])

    total_possible= num_nodes * k_graph

    if total_possible == 0:
        return 0.0
    
    return num_edges/total_possible