# Project Configuration for Mini-GPT

# Training data settings
DATA_PATH = "data/input.txt"

# Model hyperparameters
BLOCK_SIZE = 64        # Maximum context length (number of tokens the model sees at once)
BATCH_SIZE = 16        # Number of independent sequences processed in parallel
EMBED_DIM = 64         # Dimensionality of the token embeddings (d_model)
NUM_HEADS = 4          # Number of attention heads (d_k = EMBED_DIM // NUM_HEADS = 16)
NUM_LAYERS = 3         # Number of stacked Transformer blocks
DROPOUT = 0.1          # Dropout rate for regularization

# Training settings
LEARNING_RATE = 1e-3   # Learning rate for AdamW optimizer
MAX_ITERS = 1000       # Total training iterations
EVAL_INTERVAL = 100    # Evaluate loss every N iterations
EVAL_ITERS = 50        # Number of batches to estimate validation loss

# Hardware device
DEVICE = "cpu"         # Start on CPU; Apple Silicon "mps" can be enabled in Stage 7

