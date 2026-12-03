import os
import sys
import argparse
sys.path.append('../../')
import time
import math
import torch
from neurasp import NeurASP
from stable_model_hndlr import StableModelHandler
from examples.member5.dataGen import dataList, obsList, testLoader
from examples.member5.network import Net

parser = argparse.ArgumentParser()
parser.add_argument('--accStep', type=int, default=0)
parser.add_argument('--val', action='store_true')
parser.add_argument('--gradientType', type=str, default='semantic', 
                    choices=['semantic', 'log_like', 'log_entropy'],
                    help='Gradient computation method for learning')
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
nn(digit(5,i), [0,1,2,3,4,5,6,7,8,9]).
member(D,0) :- digit(0,i,N1), digit(1,i,N2), digit(2,i,N3), digit(3,i,N4), digit(4,i,N5), 
               check(D), D!=N1, D!=N2, D!=N3, D!=N4, D!=N5.
member(D,1) :- check(D), not member(D,0).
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
    os.remove('saved_models/member5_stable_models.pkl')
except OSError:
    pass

time1 = time.time()
NeurASPobj.learn(dataset, epoch=3, stableModelHandler=StableModelHandler(task='member5'), bar=True, task='member5', \
                valDataset=valDataset, accStep=accStep, gradientType=args.gradientType)
print('--- total time for training: %s seconds ---' % int(time.time() - time1) )
acc, _ = NeurASPobj.testNN('digit', testLoader)
print(f'Test Acc: {acc:0.2f}%')
print('--- total time from beginning: %s seconds ---' % int(time.time() - startTime) )