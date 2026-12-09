import os
import random

import torch
import torchvision
from torch.utils.data import Dataset
from torchvision.transforms import transforms

_DIR = os.path.dirname(os.path.abspath(__file__))

class MNIST_Addition(Dataset):

    def __init__(self, dataset, examples):
        self.data = list()
        self.dataset = dataset
        with open(examples) as f:
            for line in f:
                line = line.strip().split(' ')
                self.data.append(tuple([int(i) for i in line]))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        i1, i2, l = self.data[index]
        return self.dataset[i1][0], self.dataset[i2][0], l

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081, ))])
train_dataset = MNIST_Addition(torchvision.datasets.MNIST(root=os.path.join(_DIR, 'data'), train=True, download=True, transform=transform), os.path.join(_DIR, 'data/train_data.txt'))
test_loader = torch.utils.data.DataLoader(torchvision.datasets.MNIST(os.path.join(_DIR, 'data'), train=False, transform=transform), batch_size=1000, shuffle=True)

BATCH_SIZE = 50

# One (data, obs) pair per training example, not batched yet so that they can be sorted first
train_examples = []
for idx in range(len(train_dataset)):
    img1, img2, l = train_dataset[idx]
    # The input id is the pair of MNIST image indices from train_data.txt, not the image tensors
    in1, in2, _ = train_dataset.data[idx]
    train_examples.append(({'i1': img1, 'i2': img2, 'id': (in1, in2)}, f':- not addition(i1, i2, {l}).'))

def make_batches(examples, batch_size=BATCH_SIZE):
    """Shuffle (data, obs) pairs, then group them into batches. Returns dataList, obsList."""
    # examples = random.sample(examples, len(examples))
    dataList = []
    obsList = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        dataList.append({
            'i1': torch.stack([data['i1'] for data, _ in chunk]),
            'i2': torch.stack([data['i2'] for data, _ in chunk]),
            'id': [data['id'] for data, _ in chunk],
        })
        obsList.append([obs for _, obs in chunk])
    return dataList, obsList
