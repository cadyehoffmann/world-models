
import numpy as np
from PIL import Image

IMAGE_SIZE = 64


def preprocess_observation(obs):
    image = Image.fromarray(obs)

    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    return np.asarray(
        image, dtype=np.uint8
    ).copy()
