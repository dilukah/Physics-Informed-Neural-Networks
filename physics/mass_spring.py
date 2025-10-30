import torch
from config import OMEGA, ZETA
from physics.base_physics import PhysicsModel

class MassSpringDamper(PhysicsModel):
    """Damped mass–spring system with control input u(t)."""

    def residual(self, model, t):
        t.requires_grad_(True)
        out = model(t)
        x = out[:, [0]]
        u = out[:, [1]]

        # First derivative
        x_t = torch.autograd.grad(
            x, t, grad_outputs=torch.ones_like(x),
            create_graph=True, retain_graph=True
        )[0]

        # Second derivative
        x_tt = torch.autograd.grad(
            x_t, t, grad_outputs=torch.ones_like(x_t),
            create_graph=True, retain_graph=True
        )[0]

        # ODE residual: x'' + 2ζωx' + ω²x - u = 0
        return x_tt + 2 * ZETA * OMEGA * x_t + (OMEGA**2) * x - u

    def initial_conditions(self, model):
        device = next(model.parameters()).device  # get model device
        t0 = torch.tensor([[0.0]], requires_grad=True, device=device)

        out = model(t0)
        x = out[:, [0]]

        x_t = torch.autograd.grad(
            x, t0, grad_outputs=torch.ones_like(x),
            create_graph=True
        )[0]

        x0 = x[0, 0]
        x_dot0 = x_t[0, 0]
        return (x0 - 1.0)**2 + (x_dot0 - 0.0)**2