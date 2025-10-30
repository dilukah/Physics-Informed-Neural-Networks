import torch
from physics.base_physics import PhysicsModel

class Pendulum(PhysicsModel):
    """Inverted pendulum with control input u(t)."""

    def residual(self, model, t):
        """
        Pendulum dynamics:
        theta'' + sin(theta) = u(t)
        """
        device = next(model.parameters()).device
        t = t.to(device)
        t.requires_grad_(True)

        out = model(t)
        theta = out[:, [0]]  # angle, shape [batch,1]
        u = out[:, [1]]      # control, shape [batch,1]

        # First derivative theta'
        theta_t = torch.autograd.grad(
            theta, t, grad_outputs=torch.ones_like(theta),
            create_graph=True, retain_graph=True
        )[0]

        # Second derivative theta''
        theta_tt = torch.autograd.grad(
            theta_t, t, grad_outputs=torch.ones_like(theta_t),
            create_graph=True, retain_graph=True
        )[0]

        # Physics residual
        return theta_tt + torch.sin(theta) - u

    def initial_conditions(self, model):
        """
        Initial condition: theta(0) = pi (upside down), theta'(0) = 0
        """
        device = next(model.parameters()).device
        t0 = torch.tensor([[0.0]], requires_grad=True, device=device)

        out = model(t0)
        theta = out[:, [0]]  # shape [1,1]

        theta_t = torch.autograd.grad(
            theta, t0, grad_outputs=torch.ones_like(theta),
            create_graph=True
        )[0]

        # Scalars for IC loss
        theta0 = theta[0, 0]
        theta_dot0 = theta_t[0, 0]

        # Initial condition loss: (theta - pi)^2 + (theta_dot - 0)^2
        return (theta0 - 3.14159265)**2 + (theta_dot0 - 0.0)**2