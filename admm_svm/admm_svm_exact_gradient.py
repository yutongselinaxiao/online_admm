from typing import NamedTuple, Tuple, Optional
import jax
import jax.numpy as jnp
from jax import lax
from tqdm import trange
import matplotlib.pyplot as plt
import os

jax.config.update("jax_enable_x64", True)

root_dir = "exact_gradient_results"
os.makedirs(root_dir, exist_ok=True)


class ADMMState(NamedTuple):
    x: jnp.ndarray
    y: jnp.ndarray
    lam: jnp.ndarray
    y_prev: jnp.ndarray
