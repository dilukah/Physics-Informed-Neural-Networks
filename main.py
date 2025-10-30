import torch
import matplotlib.pyplot as plt
import config as cfg
from physics.mass_spring import MassSpringDamper
from networks import ControlPINN
import os

torch.manual_seed(cfg.SEED)

def train():
    physics = MassSpringDamper()
    model = ControlPINN().to(cfg.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)

    t = torch.linspace(cfg.T_START, cfg.T_END, cfg.N_POINTS).view(-1, 1).to(cfg.DEVICE)

    for epoch in range(cfg.EPOCHS):
        optimizer.zero_grad()
        total_loss, phys_loss, cost_loss = physics.total_loss(model, t)
        total_loss.backward()
        optimizer.step()

        if epoch % cfg.PRINT_INTERVAL == 0:
            print(f"Epoch {epoch}: total={total_loss.item():.6f}, physics={phys_loss:.6f}, cost={cost_loss:.6f}")

    if cfg.SAVE_MODEL:
        os.makedirs(cfg.SAVE_PATH, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(cfg.SAVE_PATH, f"{cfg.PHYSICS_MODEL}_pinn.pt"))

    return model


def plot_response(model):
    t_test = torch.linspace(cfg.T_START, cfg.T_END, 400).view(-1, 1).to(cfg.DEVICE)
    with torch.no_grad():
        out = model(t_test)
        x = out[:, 0].cpu()
        u = out[:, 1].cpu()

    plt.figure(figsize=(8, 4))
    plt.subplot(2, 1, 1)
    plt.plot(t_test.cpu(), x, label="x(t)")
    plt.ylabel("Displacement")
    plt.legend()

    plt.subplot(2, 1, 2)
    plt.plot(t_test.cpu(), u, label="u(t)", color="r")
    plt.xlabel("Time (s)")
    plt.ylabel("Control Input")
    plt.legend()

    plt.suptitle(f"{cfg.PHYSICS_MODEL.replace('_', ' ').title()} PINN Response ({cfg.T_START}-{cfg.T_END} s)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    model = train()
    if cfg.PLOT_RESULTS:
        plot_response(model)