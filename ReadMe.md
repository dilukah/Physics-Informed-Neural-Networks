## Physics-Informed Neural Networks for Control of Dynamical Systems

Using Physics-Informed Neural Networks (PINNs) to model and control classical dynamical systems, including:

1. Mass–Spring–Damper system

2. Inverted pendulum with control input

### Experiments
#### Physics Weight Scaling (W_PHYSICS)

W_PHYSICS = 1 : Network balances physics, IC, and control.


![pendulum_pw_1](results/pendulum_pw_1.png)
Figure 1: Pendulum PINN Response (W_PHYSICS = 1)

W_PHYSICS = 0.1 : Physics residual weakly enforced; trajectory deviates from ODE.

![pendulum_lamda_0.1](results/pendulum_pw_0.1.png)
Figure 2: Pendulum PINN Response (W_PHYSICS = 0.1)
#### Control Cost Weight (LAMBDA_U)

LAMBDA_U = 0.1 : Network penalizes control effort moderately; aggressive stabilization.


![pendulum_lamda_0.1](results/pendulum_lamda_0.1.png)
Figure 3: Pendulum Angle and Control Input (LAMBDA_U = 0.1)

LAMBDA_U = 0.01 : Weak control penalty; network can apply larger control to stabilize faster.

![pendulum_lamda_0.01](results/pendulum_lamda_0.01.png)
Figure 4: Pendulum Angle and Control Input (LAMBDA_U = 0.01)


#### Configurable Parameters (config.py)

W_PHYSICS, W_IC, W_COST : weights for physics, IC, and control cost.

LAMBDA_U : control cost penalty.

T_START, T_END : time horizon.

N_POINTS : number of collocation points.

PHYSICS_MODEL : system to simulate (“pendulum” or “mass_spring”).

DEVICE : "cpu" or "cuda".

#### Reference:

Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. Journal of Computational physics, 378, 686-707.