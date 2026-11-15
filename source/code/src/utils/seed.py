import torch
import numpy as np
import random

def seed_all(seed_value):
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
    if torch.mps.is_available():
        torch.mps.manual_seed(seed_value)
    try:
        import torch_xla.core.xla_model as xm
        xm.set_rng_state(seed_value)
    except ImportError:
        pass
    torch.backends.cudnn.deterministic = True

    np.random.seed(seed_value)
    random.seed(seed_value)
