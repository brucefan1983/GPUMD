import numpy as np
import matplotlib.pyplot as plt

with open("dump.xyz") as f:
    n = int(f.readline())
    force_gpumd = np.loadtxt(f.readlines()[-n:], usecols=(4, 5, 6))
force_nep = np.loadtxt("../qnep_train/force_train.out")[-n:, :3]
difference = force_gpumd - force_nep

print(f"Maximum absolute force difference: {np.max(np.abs(difference)):.3e} eV/Å")
print(f"RMS force difference: {np.sqrt(np.mean(difference**2)):.3e} eV/Å")

fig, ax = plt.subplots()
ax.plot(difference)
ax.set_xlabel("Atom index")
ax.set_ylabel("Force difference (eV/Å)")
fig.tight_layout()

fig.savefig("force_difference.png", dpi=200)
plt.close(fig)
