import torch


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42


PHYSICS_MODEL = "pendulum"  # options: mass_spring, pendulum, etc.


# Time domain
T_START = 0.0
T_END = 2.0          # seconds
N_POINTS = 200        # training samples in [T_START, T_END]


# Training parameters
EPOCHS = 5000
LEARNING_RATE = 1e-3
PRINT_INTERVAL = 500


# Loss and cost weights

LAMBDA_U = 0.1   # control effort penalty
W_PHYSICS = 1.0
W_IC = 1.0
W_COST = 1.0


# Physical constants (for mass-spring-damper)
OMEGA = 2.0 * torch.pi  # natural frequency (rad/s)
ZETA = 0.1              # damping ratio


# Network architecture

HIDDEN_DIM = 64
NUM_LAYERS = 2
ACTIVATION = "tanh"


# Output settings

SAVE_MODEL = True
SAVE_PATH = "./models/"
PLOT_RESULTS = True