import numpy as np
import matplotlib.pyplot as plt

energy = np.loadtxt("energy_train.out", comments="#")
force = np.loadtxt("force_train.out", comments="#")
loss = np.loadtxt("loss.out", comments="#")

# Energy parity
fig, ax = plt.subplots()
ax.plot(energy[:, 1], energy[:, 0], ".", markersize=8)
rmse = 1000 * np.sqrt(np.mean((energy[:, 0] - energy[:, 1])**2))
ax.text(0.05, 0.95, f"RMSE = {rmse:.2f} meV/atom", transform=ax.transAxes, va="top")
limits = [min(energy.min(axis=0)), max(energy.max(axis=0))]
ax.plot(limits, limits, "--")
ax.set_xlabel("Reference energy (eV/atom)")
ax.set_ylabel("qNEP energy (eV/atom)")
ax.set_aspect("equal", adjustable="box")
fig.tight_layout()
fig.savefig("energy_parity.png", dpi=200)
plt.close(fig)

# Force parity
fig, ax = plt.subplots()
reference_force = force[:, 3:6].ravel()
predicted_force = force[:, 0:3].ravel()
ax.plot(reference_force, predicted_force, ".", markersize=4)
rmse = 1000 * np.sqrt(np.mean((predicted_force - reference_force)**2))
ax.text(0.05, 0.95, f"RMSE = {rmse:.2f} meV/Å", transform=ax.transAxes, va="top")
limits = [min(reference_force.min(), predicted_force.min()),
          max(reference_force.max(), predicted_force.max())]
ax.plot(limits, limits, "--")
ax.set_xlabel("Reference force (eV/Å)")
ax.set_ylabel("qNEP force (eV/Å)")
ax.set_aspect("equal", adjustable="box")
fig.tight_layout()
fig.savefig("force_parity.png", dpi=200)
plt.close(fig)

# Training history
fig, ax = plt.subplots()
generation = np.arange(1, len(loss) + 1) * 100
for column, label in zip(range(1, 6), ["Total", "L1", "L2", "Energy train", "Force train"]):
    ax.loglog(generation, loss[:, column], label=label)
ax.set_xlabel("Generation")
ax.set_ylabel("Loss / RMSE")
ax.legend()
fig.tight_layout()
fig.savefig("training_history.png", dpi=200)
plt.close(fig)
