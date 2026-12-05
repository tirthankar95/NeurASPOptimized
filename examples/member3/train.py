import os
import sys
import argparse
import logging
sys.path.append('../../')
import time
import math
import torch
from examples.member3.dataGen import dataList, obsList, testLoader
from examples.member3.network import Net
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

startTime = time.time()

######################################
# The NeurASP program can be written in the scope of ''' Rules '''
# It can also be written in a file
######################################

dprogram = '''
nn(digit(3,i), [0,1,2,3,4,5,6,7,8,9]).
member(D,0) :-  digit(0,i,N1), digit(1,i,N2), digit(2,i,N3), 
                check(D), D!=N1, D!=N2, D!=N3.
member(D,1) :-  check(D), not member(D,0).
'''

########
# Define nnMapping and optimizers, initialze NeurASP object
########

m = Net()
nnMapping = {'digit': m}
optimizers = {'digit': torch.optim.Adam(m.parameters(), lr=0.001)}

NeurASPobj = NeurASP(dprogram, nnMapping, optimizers, gpu=gpu)
dataset = list(zip(dataList, obsList))

if args.val:
    accStep, gpu = 1, True
    valDataset = testLoader

if args.redux:
    accStep = 0
    reduxStep, gpu = math.ceil(len(dataset)/32), True
    valDataset = testLoader
    
########
# Start training and testing
########
# remove the saved models to fairly check total training time
try:
    os.remove('saved_models/member3_stable_models.pkl')
except OSError:
    pass

time1 = time.time()
NeurASPobj.learn(dataset, epoch=1, stableModelHandler=StableModelHandler(task='member3'), bar=True, task='member3', \
                valDataset=valDataset, accStep=accStep, gradientType=args.gradientType)
print('--- total time for training: %s seconds ---' % int(time.time() - time1) )
acc, _ = NeurASPobj.testNN('digit', testLoader)
print(f'Test Acc: {acc:0.2f}%')
print('--- total time from beginning: %s seconds ---' % int(time.time() - startTime) )