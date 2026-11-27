"""CoroFound: two-stage vision-language pretraining for coronary CTA.

Public API
----------
    from corofound import CoroFoundCLIP, CoroFoundClassifier
    from corofound.models import build_clip_model, build_classifier
"""

from .models.clip import CoroFoundCLIP, CoroFoundCLIPConfig
from .models.classifier import CoroFoundClassifier

__version__ = "0.1.0"

__all__ = [
    "CoroFoundCLIP",
    "CoroFoundCLIPConfig",
    "CoroFoundClassifier",
    "__version__",
]
