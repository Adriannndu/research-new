import pandas as pd
import numpy as np




hdr_cols = ["event_in_file", "b_fm", "n_total", "n_nuc", "n_pi",
            "set_id", "dr_fm", "dp_gevc", "n_nucleons"]
part_cols = ["A", "Z", "N", "px", "py", "pz"]   # momenta in GeV/c

def read_events(path):
    headers = []
    particles = []
    event_idx = 0                      # our own event counter

    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                break                  # end of file
            if not line.strip():
                continue               # skip empty lines

            h = line.split()
            n_total = int(h[2])
            n_nuc = int(h[3])

            headers.append([event_idx] + [float(x) for x in h])

            for i in range(n_total):
                p = f.readline().split()
                if i < n_nuc:          # pions come last, so skip them
                    particles.append([event_idx] + [float(x) for x in p])

            event_idx += 1

    hdr = pd.DataFrame(headers, columns=["event_idx"] + hdr_cols)
    parts = pd.DataFrame(particles, columns=["event_idx"] + part_cols)
    for c in ["n_total", "n_nuc", "n_pi", "set_id", "n_nucleons"]:
        hdr[c] = hdr[c].astype(int)
    for c in ["A", "Z", "N"]:
        parts[c] = parts[c].astype(int)
    return hdr, parts

hdr, parts = read_events("124xe112sn_pi_nch_90k.data")

hdr, parts = read_events("124xe112sn_pi_nch_90k.data")     # function from before

# Momenta: GeV/c -> MeV/c
for c in ["px", "py", "pz"]:
    parts[c + "_mevc"] = parts[c] * 1000
parts = parts.drop(columns=["px", "py", "pz"])
parts["pT_mevc"] = np.hypot(parts.px_mevc, parts.py_mevc)

# Species name from (A, Z)
species = {(1,1):"p", (1,0):"n", (2,1):"d", (3,1):"t", (3,2):"3He", (4,2):"4He"}
mass_mev = {"p":938.272, "n":939.565, "d":1875.613,
            "t":2808.921, "3He":2808.391, "4He":3727.379}
parts["species"] = [species.get((a, z), "other") for a, z in zip(parts.A, parts.Z)]

# Rapidity (beam is along +z)
m = parts.species.map(mass_mev)
E = np.sqrt(parts.px_mevc**2 + parts.py_mevc**2 + parts.pz_mevc**2 + m**2)
parts["y"] = 0.5 * np.log((E + parts.pz_mevc) / (E - parts.pz_mevc))

# Charged multiplicity = number of nuclear particle lines with Z > 0
mc = parts[parts.Z > 0].groupby("event_idx").size()
hdr["m_charged"] = hdr.event_idx.map(mc).fillna(0).astype(int)

# Put the key header values on each particle row
parts = parts.merge(
    hdr[["event_idx", "b_fm", "set_id", "dr_fm", "dp_gevc"]],
    on="event_idx")

hdr.to_csv("events.csv", index=False)
parts.to_csv("particles.csv", index=False)

import matplotlib.pyplot as plt

# Each event appears 25 times, once for each (dr, dp) set.
# Use one set only, or you count each event 25 times.
sel = hdr[np.isclose(hdr.dr_fm, 3.5) & np.isclose(hdr.dp_gevc, 0.35)]
psel = parts[np.isclose(parts.dr_fm, 3.5) & np.isclose(parts.dp_gevc, 0.35)]
n_ev = len(sel)

fig, ax = plt.subplots(2, 3, figsize=(16, 9))

# 1. Multiplicity distribution
ax[0,0].hist(sel.m_charged, bins=60, histtype="step")
ax[0,0].set(xlabel="Charged multiplicity", ylabel="Events")

# 2. Impact parameter distribution
ax[0,1].hist(sel.b_fm, bins=50, histtype="step")
ax[0,1].set(xlabel="b (fm)", ylabel="Events")

# 3. b versus multiplicity
h = ax[0,2].hist2d(sel.m_charged, sel.b_fm, bins=[50, 50], cmin=1)
plt.colorbar(h[3], ax=ax[0,2])
prof = sel.groupby(pd.cut(sel.m_charged, 30), observed=True).agg(
    m=("m_charged", "mean"), b=("b_fm", "mean"))
ax[0,2].plot(prof.m, prof.b, "r-o", ms=3)
ax[0,2].set(xlabel="Charged multiplicity", ylabel="b (fm)")

# 4. pT spectra
for name in ["p", "d", "t", "3He", "4He"]:
    s = psel[psel.species == name]
    cnt, edges = np.histogram(s.pT_mevc, bins=40, range=(0, 1200))
    ax[1,0].step(edges[:-1], cnt / n_ev, where="post", label=name)
ax[1,0].set(xlabel="$p_T$ (MeV/c)", ylabel="Particles per event per bin", yscale="log")
ax[1,0].legend()

# 5. Rapidity spectra
for name in ["p", "d", "t", "3He", "4He"]:
    s = psel[psel.species == name]
    cnt, edges = np.histogram(s.y.dropna(), bins=40, range=(-1.5, 2.5))
    ax[1,1].step(edges[:-1], cnt / n_ev, where="post", label=name)
ax[1,1].set(xlabel="$y$", ylabel="Particles per event per bin")
ax[1,1].legend()

# 6. pz spectra
for name in ["p", "d", "t"]:
    s = psel[psel.species == name]
    cnt, edges = np.histogram(s.pz_mevc, bins=40, range=(-1500, 3000))
    ax[1,2].step(edges[:-1], cnt / n_ev, where="post", label=name)
ax[1,2].set(xlabel="$p_z$ (MeV/c)", ylabel="Particles per event per bin", yscale="log")
ax[1,2].legend()

plt.tight_layout()
plt.savefig("first_plots.png", dpi=150)
plt.show()