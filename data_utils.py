import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import Subset

def load_fashion_mnist():
    transform = transforms.Compose([transforms.ToTensor(),
                                    transforms.Normalize((0.5,), (0.5,))])
    train_dataset = datasets.FashionMNIST('F_MNIST_data', download=True, train=True, transform=transform)
    validation_dataset = datasets.FashionMNIST('F_MNIST_data', download=True, train=False, transform=transform)
    return train_dataset, validation_dataset


def create_data_loaders(train_dataset, validation_dataset, batch_size=32):
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    validation_loader = torch.utils.data.DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, validation_loader


def remove_class(dataset, rm_class):
    class_to_remove = {rm_class}
    indices = []
    
    for i in range(len(dataset)):
        _, label = dataset[i]
        if label not in class_to_remove:
            indices.append(i)
            
    return Subset(dataset, indices)


def remove_classes_percentage(dataset, random_classes, class_count):
    samples_to_keep = {}
    
    for class_id in random_classes:
        total_sample = class_count[class_id]
        keep_amount = total_sample //2
        samples_to_keep[class_id] = keep_amount
    
    per_class_indices = {class_id: 0 for class_id in random_classes}
    indices = []
    
    for i in range(len(dataset)):
        _, label = dataset[i]
        if label in random_classes:
            if per_class_indices[label] < samples_to_keep[label]:
                indices.append(i)
                per_class_indices[label] +=1
            
        else:
            indices.append(i)
            
    return Subset(dataset, indices)