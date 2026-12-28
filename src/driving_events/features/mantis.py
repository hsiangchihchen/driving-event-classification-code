"""Turn each window into embeddings from the pretrained model MantisV2.

MantisV2 is a foundation model for time series by Feofanov et al. Its weights stay
frozen: nothing in it is trained on driving data.
"""

import numpy as np
import torch
from mantis.architecture import MantisV2
from mantis.trainer import MantisTrainer

# The revision fixes the exact weights.
MODEL_NAME = "paris-noah/MantisV2"
MODEL_REVISION = "99fe0f548960e272fbfa4b82fd9b5b5956779dfd"

INPUT_LENGTH = 512
BATCH_SIZE = 32

# The number of threads can change some embeddings slightly.
THREADS = 4
# The study also set a seed, although the embeddings do not depend on it.
SEED = 20260723


def load_mantis(checkpoint: str | None = None) -> MantisTrainer:
    """Load the frozen model from a local folder or, by default, from Hugging Face.

    The output is taken from the third transformer block (index 2). It joins the class
    token with the mean of all other tokens, which gives 512 values per signal. The
    MantisV2 authors give these settings to reproduce their own results.
    """
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    network = MantisV2(device="cpu", return_transf_layer=2, output_token="combined")
    if checkpoint:
        network = network.from_pretrained(checkpoint)
    else:
        network = network.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    network.requires_grad_(False)
    return MantisTrainer(device="cpu", network=network)


def mantis_embeddings(signals: np.ndarray, model: MantisTrainer) -> np.ndarray:
    """Compute the embeddings of all windows.

    Each signal is stretched from 160 to 512 values by linear interpolation, because the
    model was pretrained on series of this length. It is then encoded on its own, with
    the model in evaluation mode.

    Args:
        signals: Input signals of shape (windows, 6, 160).
        model: Model from ``load_mantis``.

    Returns:
        Array of shape (windows, 3072): 512 values for each of the six signals.
    """
    stretched = torch.nn.functional.interpolate(
        torch.from_numpy(signals), size=INPUT_LENGTH, mode="linear", align_corners=False
    )
    return model.transform(stretched.numpy(), batch_size=BATCH_SIZE)


def embed_test_windows_separately(
    signals: np.ndarray, is_test: np.ndarray, model: MantisTrainer
) -> np.ndarray:
    """Compute the embeddings in one run for the test windows and one for all others.

    The study did the same. An embedding can change slightly with the size of its batch,
    and the last batch of each run is smaller.

    Args:
        signals: Input signals of shape (windows, 6, 160).
        is_test: For each window, whether it belongs to the test split.
        model: Model from ``load_mantis``.

    Returns:
        The same array as ``mantis_embeddings``, in the order of ``signals``.
    """
    runs = [np.flatnonzero(~is_test), np.flatnonzero(is_test)]
    embeddings = [mantis_embeddings(signals[rows], model) for rows in runs if len(rows)]
    original_order = np.argsort(np.concatenate(runs))
    return np.concatenate(embeddings)[original_order]
