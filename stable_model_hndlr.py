"""
Handles creating, loading, and storing stable models for a given task.

Two dictionaries are kept:
- stableModels: stable models per observation (output label). Never compacted, so it holds the originals.
- inputStableModels: stable models per input id (e.g. the MNIST image indices of an example).
  Training fetches from here, and compaction is applied here.

Both are cached in saved_models/{task}_stable_models.pkl so that
training does not have to re-run clingo on every run.
"""
import os
import torch
import pickle


class StableModelHandler:
    def _load(self):
        """Load the cache file if it exists. Returns True on success."""
        try:
            with open(self.path, 'rb') as fp:
                obj = pickle.load(fp)
        except FileNotFoundError:
            print(f"Cache file not found {self.path}. Will generate new stable models.")
            return False
        if isinstance(obj, dict) and 'label' in obj and 'input' in obj:
            self.stableModels, self.inputStableModels = obj['label'], obj['input']
        else:
            # Old cache format: a single per-observation dictionary, no per-input entries yet
            self.stableModels, self.inputStableModels = obj, {}
        return True


    def __init__(self, task, mvpp=None, observations=None, override=False, opt=False):
        """
        @param task: name of the task, used to build the cache file name
        @param mvpp: an MVPP object used to generate stable models (needed when generating)
        @param observations: iterable of observation strings to generate stable models for
        @param override: if True, ignore any cached file, regenerate, and overwrite the cache
        @param opt: if True, only keep optimal stable models (passed to find_k_SM_under_obs)
        """
        self.task = task
        self.path = f'saved_models/{task}_stable_models.pkl'
        self.models_compacted = 0
        self.stableModels = {}
        self.inputStableModels = {}
        self.accuracy_to_remove = {
            0.5:  0.01, # Remove at most 10% of the models
            0.6:  0.02, # Remove at most 15% of the models
            0.7:  0.03, # Remove at most 20% of the models
            0.8:  0.04, # Remove at most 25% of the models
            0.9:  0.05, # Remove at most 30% of the models
            0.95: 0.06  # Remove at most 35% of the models
        }
        if not override and self._load():
            print("Using cached stable model file.")
            return
        print('Removing cached stable model file if it exists.')
        os.remove(self.path) if os.path.exists(self.path) else None
        # No cache: stable models are computed on demand; optionally pre-generate them here
        if mvpp is not None and observations is not None:
            self.generate(mvpp, observations, opt=opt)


    def generate(self, mvpp, observations, opt=False):
        """Compute stable models for each observation, similar to find_k_SM_under_obs with k=0."""
        for obs in observations:
            self.getStableModel(obs, mvpp, opt=opt)
        return self.stableModels


    def sortBySize(self, dataset, mvpp, opt=False):
        """
        Return the dataset sorted in ascending order of the number of stable models of each example's observation.
        @param dataset: a list of (data, obs) pairs, where obs is a single observation string
        @param mvpp: an MVPP object used to compute missing stable models
        """
        return sorted(dataset, key=lambda pair: len(self.getStableModel(pair[1], mvpp, opt=opt)))


    def save(self):
        """Write both dictionaries to the cache file."""
        print(f'Total Compacted: {self.models_compacted}')
        os.makedirs('saved_models', exist_ok=True)
        with open(self.path, 'wb') as fp:
            pickle.dump({'label': self.stableModels, 'input': self.inputStableModels}, fp)


    def hasStableModel(self, obs):
        return obs in self.stableModels


    def _labelStableModels(self, obs, mvpp=None, opt=False):
        """Stable models for an observation (output label), computed once and stored in stableModels."""
        if obs not in self.stableModels:
            if mvpp is None:
                raise KeyError(f"No stable models stored for observation: {obs}")
            self.stableModels[obs] = mvpp.find_k_SM_under_obs(obs, k=0, opt=opt)
        return self.stableModels[obs]


    def getStableModel(self, obs, mvpp=None, opt=False, inputId=None):
        """
        Return the stable models for one training example. The entry is keyed by inputId when given,
        otherwise by obs. If it is missing, it is copied from the per-observation stable models.
        """
        key = obs if inputId is None else inputId
        if key not in self.inputStableModels:
            self.inputStableModels[key] = self._labelStableModels(obs, mvpp, opt=opt)
        return self.inputStableModels[key]


    def getOriginalStableModel(self, obs, mvpp=None, opt=False):
        """
        Return the original (uncompacted) stable models for an observation. Used for accuracy evaluation.
        The per-observation dictionary is never compacted, so it holds the originals.
        """
        return self._labelStableModels(obs, mvpp, opt=opt)


    def _removalFraction(self, x_acc):
        """Fraction of models allowed to be removed for accuracy x_acc: the largest table entry <= x_acc, else 0."""
        fraction = 0.0
        for acc in sorted(self.accuracy_to_remove):
            if x_acc >= acc:
                fraction = self.accuracy_to_remove[acc]
        return fraction


    def compactStableModel(self, obs, probs, x_acc, type='polynomial', inputId=None):
        """
        Remove low-probability stable models for one training example and store the result.
        @param obs: the observation of the example
        @param probs: one probability per stored model of the example, in the same order as the stored models
        @param x_acc: accuracy threshold for compacting stable models
        @param type: type of thresholding to use ('linear', 'polynomial' supported)
        @param inputId: the input id of the example; defaults to obs
        """
        key = obs if inputId is None else inputId
        models = self.inputStableModels[key]
        N = len(models)
        if x_acc < max(0.50, 1/N) or N <= 1:
            return
        if type == 'linear':
            th = (probs.max() - probs.min()) * x_acc + probs.min()
        elif type == 'polynomial':
            th = (probs.max() - probs.min()) * x_acc**2 + probs.min()
        else:
            raise ValueError(f"Unsupported threshold type: {type}")
        if len(models) != len(probs):
            raise ValueError(f"Got {len(probs)} probabilities for {len(models)} stable models.")
        
        # Option 1.
        if N > 100:
            order = sorted(range(N), key=lambda i: float(probs[i]))
            mx_models_removed = max(1, int(self._removalFraction(x_acc) * N))
            good_models = sorted(order[mx_models_removed:])
            kept_v1 = models[torch.tensor(good_models, dtype=torch.long)]
            kept_v2 = torch.stack([m for m, p in zip(models, probs) if p >= th])
            if kept_v1.shape[0] > kept_v2.shape[0]: kept = kept_v1
            else: kept = kept_v2
        else:
        # Option 2.
            kept = torch.stack([m for m, p in zip(models, probs) if p >= th])
        
        if kept.shape[0] < models.shape[0]:
            self.models_compacted += models.shape[0] - kept.shape[0]
        self.inputStableModels[key] = kept
