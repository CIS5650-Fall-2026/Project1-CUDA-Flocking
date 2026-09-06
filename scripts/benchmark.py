"""Reproduce release benchmarks and figures. Run from the repository root."""
import argparse, csv, io, random, statistics, subprocess
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--plot-only', action='store_true')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
exe = root / 'build/bin/Release/cis5650_boids.exe'
output = root / 'results/benchmark.csv'
output.parent.mkdir(exist_ok=True)
modes = ['naive', 'scattered', 'coherent']
if not args.plot_only:
    configs = set()
    for n in [1000,5000,10000,20000]:
        for mode in modes:
            for visual in [0,1]: configs.add((mode,n,128,2,visual))
    for block in [32,64,128,256,512]:
        for mode in modes: configs.add((mode,10000,block,2,0))
    for mode in modes[1:]:
        for cell in [1,2]: configs.add((mode,20000,128,cell,0))
    jobs = [(c,trial) for c in sorted(configs) for trial in range(3)]
    random.Random(5650).shuffle(jobs)
    with output.open('w',newline='') as f:
        writer = None
        for i, ((mode,n,block,cell,visual),trial) in enumerate(jobs):
            command = [str(exe),'--mode',mode,'--boids',str(n),'--block',str(block),'--cell',str(cell),'--frames','200','--warmup','100']
            if not visual: command += ['--headless']
            run = subprocess.run(command,cwd=root,text=True,capture_output=True,timeout=180)
            if run.returncode: raise RuntimeError(run.stdout+run.stderr)
            lines = run.stdout.splitlines()
            header = next(j for j,line in enumerate(lines) if line.startswith('mode,n,'))
            row = next(csv.DictReader(io.StringIO('\n'.join(lines[header:header+2]))))
            row['trial'] = trial
            if writer is None:
                writer = csv.DictWriter(f,fieldnames=list(row),lineterminator='\n'); writer.writeheader()
            writer.writerow(row); f.flush()
            print(f'{i+1}/{len(jobs)} {mode} N={n} block={block} cell={cell} visual={visual}: {float(row["fps"]):.1f} fps',flush=True)
rows = list(csv.DictReader(output.open()))
def select(**filters):
    return [r for r in rows if all(r[k]==str(v) for k,v in filters.items())]
def med(data,key='fps'): return statistics.median(float(r[key]) for r in data)
plt.rcParams.update({'figure.dpi':150,'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
colors = dict(zip(modes,['#64748b','#d97706','#0284c7']))
fig,axes=plt.subplots(1,2,figsize=(11,4.3))
for visual,ax in enumerate(axes):
    for mode in modes:
        ns=[1000,5000,10000,20000]
        groups=[select(mode=mode,n=n,block=128,cell_multiplier=2,visualize=visual) for n in ns]
        values=[med(g) for g in groups]
        ax.plot(ns,values,'o-',label=mode,color=colors[mode])
        ax.fill_between(ns,[min(float(r['fps']) for r in g) for g in groups],[max(float(r['fps']) for r in g) for g in groups],color=colors[mode],alpha=.13)
    ax.set(xscale='log',yscale='log',xlabel='Number of boids',ylabel='Frames / second',title='Simulation + rendering' if visual else 'Simulation only')
    ax.grid(alpha=.2);ax.legend()
fig.suptitle('RTX 2050 | Release | block 128 | cell width 2R\nMedian of 3 trials; shading shows range',fontsize=11)
fig.tight_layout();fig.savefig(root/'images/performance-count.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4.4))
for mode in modes:
    blocks=[32,64,128,256,512]
    groups=[select(mode=mode,n=10000,block=b,cell_multiplier=2,visualize=0) for b in blocks]
    ax.plot(blocks,[med(g) for g in groups],'o-',label=mode,color=colors[mode])
ax.set(xscale='log',yscale='log',xlabel='Threads per block',ylabel='Simulation frames / second',title='10,000 boids | cell width 2R | median of 3 trials')
ax.set_xticks(blocks,labels=blocks);ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator());ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(root/'images/performance-block.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(6.5,4.2))
for i,mode in enumerate(modes[1:]):
    vals=[med(select(mode=mode,n=20000,block=128,cell_multiplier=cell,visualize=0),'wall_ms') for cell in [2,1]]
    ax.bar([i-.18,i+.18],vals,width=.32,color=['#0284c7','#d97706'])
    for x,y in zip([i-.18,i+.18],vals):ax.text(x,y,f'{y:.3f}',ha='center',va='bottom')
ax.set_xticks([0,1],labels=modes[1:]);ax.set(ylabel='Milliseconds per simulation step',title='20,000 boids | block 128 | lower is better')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color='#0284c7',label='2R: 8 cells'),Patch(color='#d97706',label='R: 27 cells')]);ax.set_ylim(0,ax.get_ylim()[1]*1.15)
fig.tight_layout();fig.savefig(root/'images/performance-cells.png');plt.close(fig)
print('Plots written to images/.')
for n in [1000,5000,10000,20000]:
    print(n,{mode:round(med(select(mode=mode,n=n,block=128,cell_multiplier=2,visualize=0)),2) for mode in modes})
