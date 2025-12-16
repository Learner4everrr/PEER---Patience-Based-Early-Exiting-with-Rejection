import os
import torch
import medmnist
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torchvision import transforms
from medmnist import INFO, Evaluator
from medmnist.dataset import MedMNIST


# 自定义 Dataset for HuggingFace Trainer
class MedMNISTDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, channel):
        self.dataset = dataset
        self.channel = channel

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        return {
            'pixel_values': image.repeat(3, 1, 1) if self.channel==1 else image,  # ViT 需要3通道
            'labels': int(label)
        }

    
def get_medmnist_datasets(dataset_name, processor, download=True, only_test=False):
    """
    Load MedMNIST datasets for training, validation, and testing.

    Args:
        dataset_name (str): Name of the MedMNIST dataset (e.g., 'pathmnist', 'dermamnist').
        processor (callable or None): A function or callable to process the datasets. If None, no processing is applied.
        download (bool): Whether to download the dataset if not already available.

    Returns:
        train_dataset, val_dataset, test_dataset: Torch datasets for training, validation, and testing.
    """
    info = INFO[dataset_name]
    print(info)
    DataClass = getattr(medmnist, info['python_class'])


    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[.5], std=[.5])  # Normalize to [-1, 1]
    ])


    print("loading dataset...")
    if only_test:
        test_dataset = MedMNISTDataset(DataClass(split='test', size=224, transform=transform, download=download, root="./src/data/medmnist"), channel=info['n_channels'])
        return test_dataset


    train_dataset = MedMNISTDataset(DataClass(split='train', size=224, transform=transform, download=download, root="./src/data/medmnist"), channel=info['n_channels'])
    val_dataset = MedMNISTDataset(DataClass(split='val', size=224, transform=transform, download=download, root="./src/data/medmnist"), channel=info['n_channels'])
    

    return train_dataset, val_dataset