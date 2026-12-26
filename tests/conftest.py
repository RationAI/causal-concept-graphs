import torch


# Small tensors on many cores: thread overhead dominates (the notebook pod sees 128 cores
# but has a quota of a few), so tests use a few threads.
torch.set_num_threads(4)
