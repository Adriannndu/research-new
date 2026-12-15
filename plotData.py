import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

df = pd.read_csv("events.csv")

x = df['n_total']      # multiplicity
y = df['b_fm']         # impact parameter b, in fm

plt.hist2d(x, y, bins=[50, 40], cmap='viridis', norm=LogNorm(vmin=1))
plt.colorbar(label='Number of events')
plt.xlabel('Multiplicity (n_total)')
plt.ylabel('b (fm)')
plt.title('Impact parameter vs. multiplicity (set 15)')
plt.show()

