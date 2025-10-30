from abc import ABC, abstractmethod
import torch
import config as cfg

class PhysicsModel(ABC):
    """Abstract base class for physics models."""

    @abstractmethod
    def residual(self, model, t):
        pass

    @abstractmethod
    def initial_conditions(self, model):
        pass

    def cost(self, x, u, lambda_u=0.1):
        """Quadratic cost: state and control effort."""
        return torch.mean(x**2) + lambda_u * torch.mean(u**2)

    def total_loss(self, model, t):
        """Compute total PINN loss including weights from config."""
        t.requires_grad_(True)
        xu = model(t)
        x = xu[:, [0]]
        u = xu[:, [1]]

        # Compute individual losses
        physics_loss = torch.mean(self.residual(model, t) ** 2)
        ic_loss = self.initial_conditions(model)
        cost_loss = self.cost(x, u, lambda_u=cfg.LAMBDA_U)

        # Apply weights from config
        total = cfg.W_PHYSICS * physics_loss + cfg.W_IC * ic_loss + cfg.W_COST * cost_loss

        return total, physics_loss.item(), cost_loss.item()