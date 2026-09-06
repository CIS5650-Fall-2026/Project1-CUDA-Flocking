"""Reproduce extra-credit comparisons (Release, serial GPU trials)."""
import argparse,csv,io,random,statistics,subprocess
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
parser=argparse.ArgumentParser()
parser.add_argument('--plot-only',action='store_true')
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
exe=root/'build/bin/Release/cis5650_boids.exe'
path=root/'results/extra-credit.csv'
modes=['coherent','loop','shared']
ns=[5000,20000,50000,100000]
if not args.plot_only:
    configs={(m,n,e,1) for m in modes for n in ns for e in [100,10]}
    configs.update({('loop',50000,10,c) for c in [0.5,1,1.5,2,3]})
    configs.update({(m,50000,10,2) for m in ['coherent','shared']})
    jobs=[(c,t) for c in sorted(configs) for t in range(3)]
    random.Random(20265650).shuffle(jobs)
    with path.open('w',newline='') as f:
        writer=None
        for i,((mode,n,extent,cell),trial) in enumerate(jobs):
            command=[str(exe),'--headless','--mode',mode,'--boids',str(n),'--block','256','--extent',str(extent),'--cell',str(cell),'--warmup','100','--frames','200']
            p=subprocess.run(command,cwd=root,capture_output=True,text=True,timeout=180,check=True)
            row=next(csv.DictReader(io.StringIO(p.stdout)));row['trial']=trial
            if writer is None: writer=csv.DictWriter(f,fieldnames=list(row),lineterminator='\n');writer.writeheader()
            writer.writerow(row);f.flush()
            print(f'{i+1}/{len(jobs)} {mode} N={n} extent={extent} cell={cell}: {row["wall_ms"]} ms',flush=True)
rows=list(csv.DictReader(path.open()))
def group(mode,n,extent,cell=1):
    return [r for r in rows if r['mode']==mode and int(r['n'])==n and float(r['extent'])==extent and float(r['cell_multiplier'])==cell]
def median(g,key='fps'):return statistics.median(float(r[key]) for r in g)
plt.rcParams.update({'figure.dpi':150,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
colors={'coherent':'#64748b','loop':'#0284c7','shared':'#d97706'}
fig,axes=plt.subplots(1,2,figsize=(11,4.4))
for ax,extent in zip(axes,[100,10]):
    for mode in modes:
        gs=[group(mode,n,extent) for n in ns]
        ax.plot(ns,[median(g) for g in gs],'o-',label=mode,color=colors[mode])
        ax.fill_between(ns,[min(float(r['fps']) for r in g) for g in gs],[max(float(r['fps']) for r in g) for g in gs],color=colors[mode],alpha=.12)
    ax.set(xscale='log',yscale='log',xlabel='Number of boids',ylabel='Simulation frames / second',title='Standard initial extent: +/-100' if extent==100 else 'Dense initial extent: +/-10')
    ax.grid(alpha=.2);ax.legend()
fig.suptitle('Extra credit | cell width R | block 256 | full simulation time\nMedian of 3 trials; shading shows range',fontsize=11)
fig.tight_layout();fig.savefig(root/'images/extra-credit-scaling.png');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10.5,4.3))
for ax,extent in zip(axes,[100,10]):
    for offset,mode in [(-.18,'loop'),(.18,'shared')]:
        values=[median(group(mode,n,extent))/median(group('coherent',n,extent)) for n in ns]
        xs=[i+offset for i in range(len(ns))]
        ax.bar(xs,values,width=.33,color=colors[mode],label=mode)
        for x,y in zip(xs,values):ax.text(x,y+.025,f'{y:.2f}x',ha='center',fontsize=9)
    ax.axhline(1,color='#64748b',linestyle='--',linewidth=1)
    ax.set_xticks(range(len(ns)),labels=['5k','20k','50k','100k'])
    ax.set(xlabel='Number of boids',ylabel='Speedup over coherent baseline',title='Standard extent' if extent==100 else 'Dense extent',ylim=(0,max(1.5,ax.get_ylim()[1]*1.2)))
    ax.legend()
fig.tight_layout();fig.savefig(root/'images/extra-credit-speedup.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4.3))
widths=[.5,1,1.5,2,3]
ax.plot(widths,[median(group('loop',50000,10,c),'wall_ms') for c in widths],'o-',label='loop: radius-derived bounds',color=colors['loop'])
for mode in ['coherent','shared']:
    ax.plot([1,2],[median(group(mode,50000,10,c),'wall_ms') for c in [1,2]],'s--',label=mode,color=colors[mode])
ax.set(xlabel='Cell width / R',ylabel='Milliseconds per simulation step',title='50,000 boids | dense extent | block 256 | lower is better')
ax.set_xticks(widths);ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(root/'images/extra-credit-cell-width.png');plt.close(fig)
for extent in [100,10]:
    for n in ns: print(extent,n,{m:round(median(group(m,n,extent),'wall_ms'),6) for m in modes})
print('Loop width sweep:',{c:median(group('loop',50000,10,c),'wall_ms') for c in widths})
