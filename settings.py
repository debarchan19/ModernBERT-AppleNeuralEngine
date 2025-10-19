import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
env_path = Path(__file__).parent / '.env'
load_dotenv(env_path)

# Default model path
MODEL_NAME_OR_PATH = os.getenv('MODEL_NAME_OR_PATH', 
    "/Users/debarchandas/workspace/nvidia-navigator/models/ModernBERT-base/models--answerdotai--ModernBERT-base/snapshots/8949b909ec900327062f0ebf497f51aef5e6f0c8")

# Default maximum sequence length
MAX_SEQ_LEN = int(os.getenv('MAX_SEQ_LEN', '1024'))

# Model specifications
EMBEDDING_DIM = int(os.getenv('EMBEDDING_DIM', '768'))

# CoreML conversion settings
MINIMUM_DEPLOYMENT_TARGET = os.getenv('MINIMUM_DEPLOYMENT_TARGET', 'macOS14')
COMPUTE_PRECISION = os.getenv('COMPUTE_PRECISION', 'FLOAT16')
COMPUTE_UNITS = os.getenv('COMPUTE_UNITS', 'CPU_AND_NE')

# Environment settings for threading
ENV_SETTINGS = {
    "OMP_NUM_THREADS": os.getenv('OMP_NUM_THREADS', '1'),
    "MKL_NUM_THREADS": os.getenv('MKL_NUM_THREADS', '1'),
    "PYTORCH_JIT": os.getenv('PYTORCH_JIT', '0')
}

def apply_env_settings():
    """Apply environment settings to os.environ"""
    for key, value in ENV_SETTINGS.items():
        os.environ[key] = value