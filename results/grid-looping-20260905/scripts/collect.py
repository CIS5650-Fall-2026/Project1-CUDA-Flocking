import csv, hashlib, json, os, random, shutil, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/'build/grid-looping-work'
OUT=Path(__file__).resolve().parents[1]
CUDA=Path(r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9')
CONFIGS=[('fixed8',0,'',8),('fixed27',0,'',27),('dynamic10',1,'10',8),('dynamic5',1,'5',8),('dynamic7p5',1,'7.5',8),('dynamic2p5',1,'2.5',8)]
def run(args, logfile, cwd=ROOT):
    with open(logfile,'w',encoding='utf-8') as log:
        p=subprocess.run(list(map(str,args)),cwd=cwd,stdout=log,stderr=subprocess.STDOUT)
    if p.returncode:
        print(Path(logfile).read_text(encoding='utf-8',errors='replace')[-7000:],flush=True)
        raise RuntimeError(f'Failed ({p.returncode}): {args}')
def prepare():
    for name,loop,width,fixed in CONFIGS:
        print(f'BUILD {name}',flush=True)
        args=['cmake','-S',ROOT,'-B',ROOT/'build',f'-DBOIDS_GRID_LOOPING={loop}',f'-DBOIDS_GRID_CELL_WIDTH={width}',f'-DBOIDS_GRID_NEIGHBOR_COUNT={fixed}','-DBOIDS_BLOCK_SIZE=128','-DBOIDS_BUILD_VALIDATION=ON']
        run(args,WORK/'logs'/f'{name}-configure.log')
        run(['cmake','--build',ROOT/'build','--config','Release','--target','cis5650_boids_benchmark','cis5650_boids_validation','--parallel','2'],WORK/'logs'/f'{name}-build.log')
        dst=WORK/'binaries'/name;dst.mkdir(exist_ok=True)
        for target in ['cis5650_boids_benchmark','cis5650_boids_validation']:
            shutil.copy2(ROOT/'build/bin/Release'/f'{target}.exe',dst/f'{target}.exe')
        run([dst/'cis5650_boids_validation.exe',OUT/'validation'/f'{name}.json'],WORK/'logs'/f'{name}-validation.log')
        print(f'VALIDATED {name}: '+(WORK/'logs'/f'{name}-validation.log').read_text(encoding='utf-8',errors='replace').splitlines()[-1],flush=True)
    print('ALL CONFIGURATIONS VALIDATED',flush=True)
def measure():
    if (OUT/'raw/headless.csv').exists(): raise RuntimeError('Existing dataset: refusing to append a second collection')
    cases=[(name,n,algorithm) for name,*_ in CONFIGS for n in [1000,5000,10000,20000] for algorithm in ['scattered','coherent']]
    rng=random.Random(20260905)
    sequence=[]
    for repeat in range(1,6):
        order=cases.copy();rng.shuffle(order)
        sequence += [(repeat,*case) for case in order]
    manifest={'collection_start':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'warmup':100,'steps':500,'independent_repeats':5,'dt':0.2,'block_size':128,'shuffle_seed':20260905,'cases':[]}
    writer=None
    with (OUT/'raw/headless.csv').open('w',newline='',encoding='utf-8') as combined:
        for seq,(repeat,name,n,algorithm) in enumerate(sequence,1):
            sample=WORK/'logs'/f'sample-{seq:03}.csv'
            if sample.exists(): sample.unlink()
            exe=WORK/'binaries'/name/'cis5650_boids_benchmark.exe'
            args=[exe,'--algorithm',algorithm,'--boids',n,'--warmup',100,'--steps',500,'--repeats',1,'--dt','0.2','--csv',sample]
            started=time.strftime('%Y-%m-%dT%H:%M:%S%z')
            run(args,WORK/'logs'/f'sample-{seq:03}.log')
            with sample.open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
            assert len(rows)==1
            row=rows[0]
            assert row['algorithm']==algorithm and int(row['boids'])==n
            row.update(configuration=name,collection_repeat=repeat,sequence=seq)
            if writer is None:
                writer=csv.DictWriter(combined,fieldnames=list(row));writer.writeheader()
            writer.writerow(row);combined.flush()
            manifest['cases'].append({'sequence':seq,'configuration':name,'algorithm':algorithm,'boids':n,'collection_repeat':repeat,'started':started,'source_csv_sha256':hashlib.sha256(sample.read_bytes()).hexdigest()})
            if seq%8==0: print(f'MEASURED {seq}/{len(sequence)}',flush=True)
    manifest['collection_end']=time.strftime('%Y-%m-%dT%H:%M:%S%z')
    manifest['raw_sha256']=hashlib.sha256((OUT/'raw/headless.csv').read_bytes()).hexdigest()
    manifest['binaries']={name:hashlib.sha256((WORK/'binaries'/name/'cis5650_boids_benchmark.exe').read_bytes()).hexdigest() for name,*_ in CONFIGS}
    manifest['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'CMakeLists.txt',*sorted((ROOT/'src').glob('*')),ROOT/'tests/grid_looping_validation.cu',ROOT/'tests/CMakeLists.txt'] if p.is_file()}
    (OUT/'collection.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('COLLECTION COMPLETE',flush=True)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Build/validate the current source and collect a randomized headless Grid-Looping experiment. Configure the root build directory first as documented in BENCHMARK.md.')
    parser.add_argument('phase',choices=['prepare','measure','all'])
    parser.add_argument('--output',type=Path,required=True,help='A new results directory; an existing headless.csv is never appended')
    args=parser.parse_args()
    OUT=args.output.resolve()
    if (OUT/'raw/headless.csv').exists():
        raise RuntimeError('Use a new output directory; the existing dataset is preserved')
    for d in [WORK/'logs',WORK/'binaries',OUT/'raw',OUT/'validation',OUT/'figures',OUT/'scripts']:
        d.mkdir(parents=True,exist_ok=True)
    for source in Path(__file__).resolve().parent.iterdir():
        if source.suffix == '.py' or source.name == 'requirements.txt':
            target=OUT/'scripts'/source.name
            if source.resolve()!=target.resolve(): shutil.copy2(source,target)
    if args.phase in ('prepare','all'): prepare()
    if args.phase in ('measure','all'): measure()
