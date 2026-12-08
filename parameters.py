import numpy as np
from relevon import Parameters

parameters = Parameters(
    values=np.log(np.array([3.0506098, 0.18395843, 48.71171, 13.259371, 51.541607, 0.26035264, 2.7762434])),
    model_id="model",
    metadata={
        "description": "Initial parameter guess",
        "source": "manual",
    },
)
