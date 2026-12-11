import argparse
import logging
import math
import time

import torch

from examples.mnistAdd.dataGen import make_batches, test_loader, train_examples
from examples.mnistAdd.network import Net
from mvpp import MVPP
from neurasp import NeurASP
from stable_model_hndlr import StableModelHandler

parser = argparse.ArgumentParser()
parser.add_argument('--accStep', type=int, default=0)
parser.add_argument('--val', action='store_true')
parser.add_argument('--redux', action='store_true')
parser.add_argument('--gradientType', type=str, default='semantic', 
                    choices=['semantic', 'log_like', 'log_entropy'],
                    help='Gradient computation method for learning')
args = parser.parse_args()
accStep = math.inf if args.accStep == -1 else args.accStep
reduxStep = math.inf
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

dprogram = '''
img(i1). img(i2).
addition(A,B,N) :- digit(0,A,N1), digit(0,B,N2), N=N1+N2.
nn(digit(1,X), [0,1,2,3,4,5,6,7,8,9]) :- img(X).
'''

m = Net()
nnMapping = {'digit': m}
optimizers = {'digit': torch.optim.Adam(m.parameters(), lr=0.001)}
NeurASPobj = NeurASP(dprogram, nnMapping, optimizers, gpu=gpu)


saveModelPath = 'examples/mnistAdd/data/model.pt'
startTime = time.time()

stableModelHandler = StableModelHandler(task='mnistAdd', override=False)
# Sort the examples by number of stable models before batching, then use the same handler for training
SORT_DATASET = False
if SORT_DATASET:
    sortedExamples = stableModelHandler.sortBySize(train_examples, MVPP(NeurASPobj.mvpp['program']))

for i in range(1):
    print(f'Epoch {i+1}...')
    time1 = time.time()
    NeurASPobj.learn(dataset, epoch=1, stableModelHandler=stableModelHandler, bar=True, task='mnistAdd', \
                    valDataset=valDataset, accStep=accStep, reduxStep=args.redux, gradientType=args.gradientType)
    time2 = time.time()
    acc, _ = NeurASPobj.testNN('digit', test_loader)
    print(f'Test Acc(Latent): {acc:0.2f}%')
    print(f'Storing the trained model into {saveModelPath}')
    torch.save(m.state_dict(), saveModelPath)
    print('--- train time: %s seconds ---' % (time2 - time1))
    print('--- test time: %s seconds ---' % (time.time() - time2))
    print('--- total time from beginning: %s minutes ---' % int((time.time() - startTime)/60) )