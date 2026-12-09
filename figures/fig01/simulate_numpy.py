"""NumPy RNG for the independently regenerated mathematical illustration."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from synthetic_split import trajectory


def simulate_chunk(rng, paths):
    increments = rng.standard_normal((1000,paths,2),dtype=np.float32)*np.float32(np.sqrt(.005))
    return trajectory([.33,0],-.3,1.,.15,increments)
