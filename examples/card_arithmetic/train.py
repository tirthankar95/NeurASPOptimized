import argparse
import json
import os
import random
import sys
import math
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from examples.card_arithmetic.dataset import CardArithmetic
from examples.card_arithmetic.network import CardNet
from mvpp import MVPP
from neurasp import NeurASP
from stable_model_hndlr import StableModelHandler

current_file_path = os.path.abspath(__file__)
parser = argparse.ArgumentParser()
parser.add_argument('--variant', type=str, default='sum_2')
parser.add_argument('--image_dir', type=str, default=f'{os.path.dirname(current_file_path)}/data')
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--learning_rate', '--lr', type=float, default=0.0001)
parser.add_argument('--weight_decay', type=float, default=0)
parser.add_argument('--epochs', type=int, default=5)
parser.add_argument('--seed', type=int)
parser.add_argument('--accStep', type=int, default=-1)
parser.add_argument('--cpu', action='store_true')
parser.add_argument('--redux', action='store_true')
parser.add_argument('--gradientType', type=str, default='semantic', 
                    choices=['semantic', 'log_like', 'log_entropy'],
                    help='Gradient computation method for learning')
args = parser.parse_args()
accStep = math.inf if args.accStep == -1 else args.accStep
reduxStep = math.inf
# Set or configure seed for reproducibility
if args.seed:
    seed = args.seed
    random.seed(seed)
    torch.manual_seed(seed)
else:
    # We generate a random number as the seed, so that the experiment run can still be reproduced
    seed = random.randint(0, 100000)
    torch.manual_seed(seed)
    random.seed(seed)

# Load Card arithmetic data for training, validation and testing
dataset = CardArithmetic(args.image_dir, args.variant)
val_dataset = CardArithmetic(args.image_dir, args.variant, 'val')
test_dataset = CardArithmetic(args.image_dir, args.variant, 'test')
dataloader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=args.batch_size)
test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size)

network = CardNet()
with open(current_dir + '/data/card_facts.lp') as file:
    program = file.read()
with open(current_dir + f'/data/card_{args.variant}.lp') as file:
    program += '\n' + file.read()

# The latent concept for each card is a number
# neural_concepts = {'card': (int(args.variant.split('_')[1][0]), [f'{num}' for num in range(52)])}
neural_mapping = {'card': network}
optimizers = {'card': torch.optim.Adam(network.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)}
neurasp_obj = NeurASP(program, neural_mapping, optimizers, gpu=not args.cpu)

stableModelHandler = StableModelHandler(task=f'card_{args.variant}', override=False)
neurasp_obj.learn(dataloader, args.epochs, stableModelHandler, lr=args.learning_rate, accStep = accStep, seed = seed,
                valDataset = val_dataloader, task = f'card_{args.variant}', bar=True, reduxStep=reduxStep, gradientType=args.gradientType)

dmvpp = MVPP(neurasp_obj.mvpp['program'])
down_acc, latent_accs = neurasp_obj.calculate_accuracies(test_dataloader, dmvpp, stableModelHandler)
print(f"Downstream test accuracy: {down_acc * 100:.2f}%.")
results = {'algorithm': 'NeurASP', 'dataset': 'CardArithmetic', 'task': f'card_{args.variant}', 'seed': seed, 'epoch': args.epochs, 'step': 0,
        'batch_size': args.batch_size, 'downstream_test_accuracy': down_acc}
for concept in latent_accs:
    results[f'{concept}_lr'] = optimizers[concept].param_groups[0]['lr']
    results[f'{concept}_weight_decay'] = optimizers[concept].param_groups[0]['weight_decay']
    if latent_accs[concept] != 'unknown':
        print(f"Latent test accuracy for {concept}: {latent_accs[concept] * 100:.2f}%")
        results[f'{concept}_nn_test_accuracy'] = latent_accs[concept]

with open(f'results/card_{args.variant}_results.jsonl', 'a') as f:
    f.write(json.dumps(results) + "\n")
