"""Recreate the phase 1 figure from public tables. No model files required."""
import csv
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"megazord-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).resolve().parents[1]/"reports/phase1"
with (OUT/"tensors.csv").open() as f:
    rows = {int(r["layer"]):float(r["n_relative_l2"])*100 for r in csv.DictReader(f)
            if r["group"]=="mlp.down_proj"}
spec = json.loads((OUT/"patches.json").read_text())["variants"]
x = list(range(42))
y = [rows[i] for i in x]
ink, gray, teal, blue = "#112c43", "#496174", "#006e65", "#365db0"
fig = plt.figure(figsize=(11.5,5.8),facecolor="white")
ax = fig.add_axes([.09,.21,.87,.55])
fig.text(.035,.927,"MEGAZORD     /     01      +      GEMMA 4 E4B-IT   →   NEMOTRON BOLT E4B",
         fontsize=10, color=teal,weight="bold")
fig.text(.035,.841,"The largest MLP output changes cluster in layers 19–22",
         fontsize=20, color=ink,weight="bold")
ax.set_ylim(0,.33)
ax.set_xlim(-.65,41.65)
ax.set_yticks([0,.05,.10,.15,.20,.25,.30])
ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=2))
ax.set_xticks([0,4,8,12,16,19,22,26,30,34,38,41])
ax.tick_params(colors=gray, length=0, pad=6, labelsize=10)
ax.spines[:].set_visible(False)
ax.axhline(0,color="#9bb0be",lw=1)
ax.grid(axis="y",color="#d5e1ea",lw=.7)
ax.set_axisbelow(True)
ax.vlines(x,0,y,color="#d1dfe8",lw=2)
ax.plot(x,y,color="#718ba0",lw=1.6,marker="o",ms=4)
for name, color, label in [("early",blue,"Control"),("middle",teal,"Candidate")]:
    data=spec[name]
    indices=data["layers"]
    values=[rows[i] for i in indices]
    ax.axvspan(indices[0]-.55,indices[-1]+.55,color=color,alpha=.075,lw=0)
    ax.vlines(indices,0,values,color=color,lw=3)
    ax.plot(indices,values,color=color,lw=2,marker="o",ms=6)
    ax.text(sum(indices)/4,max(values)+.014,label+"   "+str(indices[0])+"–"+str(indices[-1]),
            color=color,fontsize=10,ha="center",weight="bold")
ax.set_xlabel("Decoder layer (zero-based)",labelpad=8,color=gray,fontsize=10)
fig.text(.035,.043,"Each point shows the norm of the weight change divided by the original Gemma-IT matrix norm. "
         "Larger changes do not establish a performance gain.", color=gray,fontsize=9)
fig.savefig(OUT/"projections.png",dpi=175)
