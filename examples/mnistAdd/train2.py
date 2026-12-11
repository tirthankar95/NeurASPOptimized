import os
import sys

sys.path.append('../../')

import argparse
import logging
import math
import time

import torch
import torchvision
from torch.utils.data import Dataset, Subset
from torchvision.transforms import transforms

from examples.mnistAdd.network import Net, testNN
from neurasp import NeurASP
from stable_model_hndlr import StableModelHandler

dir_path = os.path.dirname(os.path.abspath(__file__))

#############################
# Construct the training and testing data
#############################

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
        i1, i2, i3, i4, l = self.data[index]
        # The input id is the tuple of the four MNIST image indices, unique per example in the file
        return self.dataset[i1][0], self.dataset[i2][0], self.dataset[i3][0], self.dataset[i4][0], l, (i1, i2, i3, i4)

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081, ))])
# used for training
trainDataset = MNIST_Addition(torchvision.datasets.MNIST(root=dir_path+'/../data/', train=True, download=True, transform=transform), dir_path+'/../data/mnistAdd2_train.txt')
# used to check training and testing accuracy
test_loader = torch.utils.data.DataLoader(torchvision.datasets.MNIST(root=dir_path+'/../data/', train=False, transform=transform), batch_size=1000)
trainLoader = torch.utils.data.DataLoader(Subset(torchvision.datasets.MNIST(root=dir_path+'/../data/', train=True, transform=transform), range(1000)), batch_size=1000)

BATCH_SIZE = 50

# One (data, obs) pair per training example, not batched yet so that they can be sorted first
train_examples = []
for idx in range(len(trainDataset)):
    i1, i2, i3, i4, l, input_id = trainDataset[idx]
    train_examples.append(({'i1': i1, 'i2': i2, 'i3': i3, 'i4': i4, 'id': input_id}, f':- not addition({l}).'))

def make_batches(examples, batch_size=BATCH_SIZE):
    """Group (data, obs) pairs into batches. Returns dataList, obsList."""
    dataList = []
    obsList = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        dataList.append({
            'i1': torch.stack([data['i1'] for data, _ in chunk]),
            'i2': torch.stack([data['i2'] for data, _ in chunk]),
            'i3': torch.stack([data['i3'] for data, _ in chunk]),
            'i4': torch.stack([data['i4'] for data, _ in chunk]),
            'id': [data['id'] for data, _ in chunk],
        })
        obsList.append([obs for _, obs in chunk])
    return dataList, obsList

parser = argparse.ArgumentParser()
parser.add_argument('--accStep', type=int, default=0)
parser.add_argument('--val', action='store_true')
parser.add_argument('--redux', action='store_true')
parser.add_argument('--gradientType', type=str, default='semantic',
                    choices=['semantic', 'log_like', 'log_entropy'],
                    help='Gradient computation method for learning')
args = parser.parse_args()
accStep = math.inf if args.accStep == -1 else args.accStep

class ColorFormatter(logging.Formatter):
    COLORS = {logging.DEBUG: '\033[36m', logging.INFO: '\033[32m', logging.WARNING: '\033[33m',
            logging.ERROR: '\033[31m', logging.CRITICAL: '\033[1;31m'}

    def format(self, record):
        color = self.COLORS.get(record.levelno, '')
        return f"{color}{super().format(record)}\033[0m"

handler = logging.StreamHandler()
handler.setFormatter(ColorFormatter('%(levelname)s: %(message)s'))
logger = logging.getLogger(__name__)
logger.addHandler(handler)
logger.setLevel(logging.INFO)

valDataset, gpu = None, None
if args.redux and args.val:
    logger.warning('--redux and --val cannot be enabled together; --val is being overridden by --redux.')
    args.val = False

dataList, obsList = make_batches(train_examples)
dataset = list(zip(dataList, obsList))

if args.val:
    accStep, gpu = 1, True
    valDataset = test_loader

if args.redux:
    valDataset = test_loader

#############################
# NeurASP program
#############################

dprogram = '''
img(i1; i2; i3; i4).
addition(N) :- digit(0,i1,N1), digit(0,i2,N2), digit(0,i3,N3), digit(0,i4,N4), N=(N1+N3)*10+N2+N4.
nn(digit(1,X), [0,1,2,3,4,5,6,7,8,9]) :- img(X).
'''

########
# Define nnMapping and optimizers, initialze NeurASP object
########

m = Net()
nnMapping = {'digit': m}
optimizers = {'digit': torch.optim.Adam(m.parameters(), lr=0.001)}
NeurASPobj = NeurASP(dprogram, nnMapping, optimizers, gpu=gpu)

########
# Start training and testing
########
startTime = time.time()
stableModelHandler = StableModelHandler(task='mnistAdd2', override=False)

print('Start training for 1 epoch...')
NeurASPobj.learn(dataset, epoch=5, stableModelHandler=stableModelHandler, bar=True, task='mnistAdd2', \
                valDataset=valDataset, accStep=accStep, reduxStep=args.redux, gradientType=args.gradientType)

device = torch.device('cpu')
# check testing accuracy
accuracy, singleAccuracy = testNN(model=m, testLoader=test_loader, device=device)
# check training accuracy
accuracyTrain, singleAccuracyTrain = testNN(model=m, testLoader=trainLoader, device=device)
print(f'Train[{accuracyTrain:0.2f}]\tTest[{accuracy:0.2f}]')
print('--- total time from beginning: %s seconds ---' % int(time.time() - startTime) )
