from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset #DataLoader: A PyTorch utility that helps load data in batches,Subset: Lets you define a smaller portion of a dataset (used here to divide MNIST among MPI ranks).
import numpy as np

def get_data(rank, size, batch_size=64):
    # Define a transform to normalize the data/preprocessing,tensor conversion
    transform = transforms.ToTensor()

    # Download and load the training dataset
    dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)

    # Split dataset by rank(ID),size(total processes)
    indices = list(range(len(dataset))) #Creates a list of indices from 0 to 59999
    split_size = len(indices) // size #number of samples each MPI process should get
    start = rank * split_size #Starting index of the subset for the current process
    end = len(indices) if rank == size - 1 else (rank + 1) * split_size
    subset_indices = indices[start:end] #Final list of indices that belong to the current process

    # Create DataLoader from subset:loads a partitioned subset of the dataset for that MPI process.
    subset = Subset(dataset, subset_indices)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=True)

    return loader
