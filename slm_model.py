
import sys
from pathlib import Path

_MODELS_DIR = Path(__file__).resolve().parent / "models"
if str(_MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(_MODELS_DIR))

from models.slm_model import (
    BookMindTransformer,
    CausalSelfAttention,
    FeedForward,
    SLMConfig,
    TransformerBlock,
)

sys.modules["slm_model"] = sys.modules[__name__]
