import os
import sys
import argparse

sys.path.append('../../')
import time
import math
import torch

from examples.add2x2.dataGen import dataList, obsList, testLoader
from examples.add2x2.network import Net
from neurasp import NeurASP
from stable_model_hndlr import StableModelHandler

parser = argparse.ArgumentParser()
parser.add_argument('--accStep', type=int, default=0)
parser.add_argument('--val', action='store_true')
args = parser.parse_args()
accStep = math.inf if args.accStep == -1 else args.accStep

valDataset, gpu = None, None
if args.val:
    accStep, gpu = 1, True
    valDataset = testLoader

startTime = time.time()

######################################
# The NeurASP program can be written in the scope of ''' Rules '''
# It can also be written in a file
######################################

dprogram = '''
nn(digit(4,i), [0,1,2,3,4,5,6,7,8,9]).
add2x2(R1,R2,C1,C2) :- digit(0,i,N1), digit(1,i,N2), digit(2,i,N3), digit(3,i,N4), R1=N1+N2, R2=N3+N4, C1=N1+N3, C2=N2+N4.
'''

########
# Define nnMapping and optimizers, initialze NeurASP object
########

m = Net()
nnMapping = {'digit': m}
optimizers = {'digit': torch.optim.Adam(m.parameters(), lr=0.001)}

NeurASPobj = NeurASP(dprogram, nnMapping, optimizers, gpu=gpu)

dataset = list(zip(dataList, obsList))

########
# Start training and testing
########

# remove the saved models to fairly check total training time
try:
    os.remove('saved_models/add2x2_stable_models.pkl')
except OSError:
    pass

time1 = time.time()
NeurASPobj.learn(dataset, epoch=3, stableModelHandler=StableModelHandler(task='add2x2'), bar=True, task='add2x2', \
                valDataset=valDataset, accStep=accStep)
print('--- total time for training: %s seconds ---' % int(time.time() - time1) )
acc, _ = NeurASPobj.testNN('digit', testLoader)
print(f'Test Acc: {acc:0.2f}%')
print('--- total time from beginning: %s seconds ---' % int(time.time() - startTime) )