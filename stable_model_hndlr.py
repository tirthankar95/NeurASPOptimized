"""
Handles creating, loading, and storing stable models for a given task.

Stable models are cached in saved_models/{task}_stable_models.pkl so that
training does not have to re-run clingo for every observation on every run.
"""
import os
import torch
import pickle


class StableModelHandler:
    def _load(self):
        """Load the cache file if it exists. Returns True on success."""
        try:
            with open(self.path, 'rb') as fp:
                self.stableModels = pickle.load(fp)
                self.originalStableModels = pickle.load(fp)
            return True
        except FileNotFoundError:
            return False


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
        # Initialize the weight factor for threshold calculation
        self.offset, self.models_compacted = 1e-15, 0
        self.stableModels, self.originalStableModels = {}, {}
        if not override and self._load():
            print("Using cached stable model file.")
            return
        print('Removing cached stable model file if it exists.')
        os.remove(self.path) if os.path.exists(self.path) else None
        # No cache: stable models are computed on demand by getStableModel; optionally pre-generate them here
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
        """Write the stable models to the cache file."""
        os.makedirs('saved_models', exist_ok=True)
        with open(self.path, 'wb') as fp:
            pickle.dump(self.stableModels, fp)


    def hasStableModel(self, obs):
        return obs in self.stableModels


    def getStableModel(self, obs, mvpp=None, opt=False):
        """
        Return the stable models for obs. If they are not stored yet, compute them with
        mvpp.find_k_SM_under_obs(obs, k=0, opt=opt) and store them.
        """
        if obs not in self.stableModels:
            if mvpp is None:
                raise KeyError(f"No stable models stored for observation: {obs}")
            self.stableModels[obs] = mvpp.find_k_SM_under_obs(obs, k=0, opt=opt)
        return self.stableModels[obs]
    
    
    def getOriginalStableModel(self, obs, mvpp=None, opt=False):
        """
        Return the original stable models for obs. If they are not stored yet, compute them with
        mvpp.find_k_SM_under_obs(obs, k=0, opt=opt) and store them.
        """
        if obs not in self.originalStableModels:
            if mvpp is None:
                raise KeyError(f"No stable models stored for observation: {obs}")
            self.originalStableModels[obs] = mvpp.find_k_SM_under_obs(obs, k=0, opt=opt)
        return self.originalStableModels[obs]
    
    
    def compactStableModel(self, obs, probs, x_acc, type = 'polynomial'):
        """
        Remove low-probability stable models for an observation.
        @param obs: the observation whose stable models to compact
        @param probs: one probability per stored model, in the same order as the stored models
        @param x_acc: accuracy threshold for compacting stable models
        @param type: type of thresholding to use ('linear', 'polynomial' supported)
        """
        models = self.stableModels[obs]
        N = len(models)
        if x_acc <= 1/N or N <= 1: 
            return
        if type == 'linear':
            th = (probs.max() - probs.min()) * x_acc + (probs.min() - self.offset)
        elif type == 'polynomial':
            th = (probs.max() - probs.min()) * x_acc**3 + (probs.min() - self.offset)
        if len(models) != len(probs):
            raise ValueError(f"Got {len(probs)} probabilities for {len(models)} stable models.")
        kept = torch.stack([m for m, p in zip(models, probs) if p >= th])
        if kept.shape[0] < models.shape[0]:
            self.models_compacted += models.shape[0] - kept.shape[0]
            print(f'Total Compacted: {self.models_compacted}')
        self.stableModels[obs] = kept
