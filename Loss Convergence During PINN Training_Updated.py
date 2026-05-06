import time
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)

# Fixed parameters
m = 0
omega = 0.5
E = 2.0

spin_values = [0.3, 0.5, 0.7, 0.9]


class TeukolskyPINN(nn.Module):
    def __init__(self):
        super(TeukolskyPINN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 50),
            nn.Tanh(),
            nn.Linear(50, 50),
            nn.Tanh(),
            nn.Linear(50, 50),
            nn.Tanh(),
            nn.Linear(50, 50),
            nn.Tanh(),
            nn.Linear(50, 1)
        )

    def forward(self, theta):
        return self.net(theta)


def teukolsky_residual(model, theta, a):
    theta = theta.clone().detach().requires_grad_(True)

    S = model(theta)

    S_theta = torch.autograd.grad(
        S,
        theta,
        grad_outputs=torch.ones_like(S),
        create_graph=True
    )[0]

    S_theta2 = torch.autograd.grad(
        S_theta,
        theta,
        grad_outputs=torch.ones_like(S_theta),
        create_graph=True
    )[0]

    sin_theta = torch.sin(theta)
    cos_theta = torch.cos(theta)

    # This follows the implemented scalar angular Teukolsky-like residual.
    residual = (
        S_theta2
        + (cos_theta / sin_theta) * S_theta
        + ((a ** 2) * (omega ** 2) * (cos_theta ** 2)
           - (m ** 2) / (sin_theta ** 2)
           + E) * S
    )

    return residual


def pde_loss(model, theta, a):
    residual = teukolsky_residual(model, theta, a)
    return torch.mean(residual ** 2)


def boundary_loss(model):
    theta_0 = torch.tensor([[0.01]], dtype=torch.float64)
    theta_pi = torch.tensor([[np.pi - 0.01]], dtype=torch.float64)

    S_0 = model(theta_0)
    S_pi = model(theta_pi)

    return (S_0 ** 2 + S_pi ** 2).mean()


def total_loss(model, theta, a, bc_weight=1.0):
    return pde_loss(model, theta, a) + bc_weight * boundary_loss(model)


def train_for_spin(a, epochs=10000, lr=1e-3, n_points=200):
    model = TeukolskyPINN()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    theta_train = torch.linspace(0.01, np.pi - 0.01, n_points).view(-1, 1)

    losses = []
    start_time = time.time()

    for epoch in range(epochs):
        optimizer.zero_grad()

        loss = total_loss(model, theta_train, a)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if epoch % 1000 == 0:
            print(f"a={a}, epoch={epoch}, loss={loss.item():.2e}")

    training_time = time.time() - start_time

    final_pde = pde_loss(model, theta_train, a).item()
    final_bc = boundary_loss(model).item()
    final_total = total_loss(model, theta_train, a).item()

    return {
        "spin_a": a,
        "final_total_loss": final_total,
        "final_pde_residual": final_pde,
        "boundary_error": final_bc,
        "epochs": epochs,
        "collocation_points": n_points,
        "training_time_seconds": training_time,
        "losses": losses
    }


all_results = []

plt.figure(figsize=(10, 6))

for a in spin_values:
    result = train_for_spin(a)
    all_results.append(result)

    plt.plot(
        np.arange(1, len(result["losses"]) + 1),
        result["losses"],
        label=f"a = {a}"
    )

plt.xlabel("Epochs")
plt.ylabel("Total loss")
plt.yscale("log")
plt.title("PINN Loss Convergence Across Spin Values")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("pinn_loss_convergence_across_spin_values.pdf")
plt.savefig("pinn_loss_convergence_across_spin_values.png")
plt.show()

table_results = []

for r in all_results:
    table_results.append({
        "Spin a": r["spin_a"],
        "Final total loss": r["final_total_loss"],
        "Final PDE residual": r["final_pde_residual"],
        "Boundary error": r["boundary_error"],
        "Epochs": r["epochs"],
        "Collocation points": r["collocation_points"],
        "Training time (s)": r["training_time_seconds"]
    })

df = pd.DataFrame(table_results)
df.to_csv("pinn_quantitative_results_across_spin_values.csv", index=False)

print(df.to_latex(index=False, float_format="%.3e"))
print(df)