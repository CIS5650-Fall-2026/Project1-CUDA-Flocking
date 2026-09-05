import argparse, csv, hashlib, json, random, shutil, subprocess, sys, time, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
parser=argparse.ArgumentParser(description='Build, validate, and collect the Shared-Memory comparison; requires configured root build/.')
parser.add_argument('stage',choices=['prepare','validate','measure'])
parser.add_argument('--output',type=Path,required=True,help='A new results directory; existing raw observations are never overwritten')
options=parser.parse_args()
OUT=options.output.resolve()
WORK=ROOT/'build'/f'{OUT.name}-work'
for directory in [WORK/'logs',WORK/'binaries',OUT/'raw',OUT/'validation']:
    directory.mkdir(parents=True,exist_ok=True)
CONFIGS=[('global',0,32),('grouped_global',1,32),('shared32',2,32),('shared64',2,64),('shared128',2,128)]
POPULATIONS=[1000,5000,10000,20000,50000,100000]
def run(args, logfile, cwd=ROOT):
    with Path(logfile).open('w',encoding='utf-8') as log:
        p=subprocess.run(list(map(str,args)),cwd=cwd,stdout=log,stderr=subprocess.STDOUT)
    if p.returncode:
        print(Path(logfile).read_text(encoding='utf-8',errors='replace')[-6000:],flush=True)
        raise RuntimeError(f'Exit {p.returncode}: {args}')
def prepare():
    for name,mode,tile in CONFIGS:
        print('BUILD '+name,flush=True)
        run(['cmake','-S',ROOT,'-B',ROOT/'build','-DBOIDS_GRID_LOOPING=0','-DBOIDS_GRID_CELL_WIDTH=','-DBOIDS_GRID_NEIGHBOR_COUNT=27','-DBOIDS_BLOCK_SIZE=128','-DBOIDS_BUILD_VALIDATION=ON',f'-DBOIDS_COHERENT_KERNEL={mode}',f'-DBOIDS_SHARED_TILE_SIZE={tile}'],WORK/'logs'/f'{name}-configure.log')
        run(['cmake','--build',ROOT/'build','--config','Release','--target','cis5650_boids_benchmark','cis5650_boids_validation','--parallel','2'],WORK/'logs'/f'{name}-build.log')
        dst=WORK/'binaries'/name;dst.mkdir(exist_ok=True)
        for target in ['cis5650_boids_benchmark','cis5650_boids_validation']:
            shutil.copy2(ROOT/'build/bin/Release'/f'{target}.exe',dst/f'{target}.exe')
    print('BUILDS COMPLETE',flush=True)
def validate():
    for name,mode,tile in CONFIGS:
        run([WORK/'binaries'/name/'cis5650_boids_validation.exe',OUT/'validation'/f'{name}.json'],WORK/'logs'/f'{name}-validation.log')
        print('VALIDATED '+name,flush=True)
def measure():
    path=OUT/'raw/headless.csv'
    if path.exists():raise RuntimeError('Refusing to overwrite an existing collection')
    cases=[(name,mode,tile,n) for name,mode,tile in CONFIGS for n in POPULATIONS]
    rng=random.Random(20260906);sequence=[]
    for repeat in range(1,6):
        order=cases.copy();rng.shuffle(order);sequence.extend((repeat,*case) for case in order)
    manifest={'collection_start':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'warmup':100,'steps':500,'dt':.2,'seed':1,'independent_repeats':5,'shuffle_seed':20260906,'block_size':128,'fixed_neighbor_cells':27,'grid_cell_width':5,'worker_blocks':'min(ceil(N/(block_size/32)), SM_count*4)','configurations':CONFIGS,'populations':POPULATIONS,'cases':[]}
    writer=None
    with path.open('w',newline='',encoding='utf-8') as combined:
        for seq,(rep,name,mode,tile,n) in enumerate(sequence,1):
            sample=WORK/'logs'/f'sample-{seq:03}.csv'
            if sample.exists():sample.unlink()
            exe=WORK/'binaries'/name/'cis5650_boids_benchmark.exe'
            args=[exe,'--algorithm','coherent','--boids',n,'--warmup',100,'--steps',500,'--repeats',1,'--dt','0.2','--csv',sample]
            started=time.strftime('%Y-%m-%dT%H:%M:%S%z');run(args,WORK/'logs'/f'sample-{seq:03}.log')
            rows=list(csv.DictReader(sample.open(newline='',encoding='utf-8')));assert len(rows)==1
            row=rows[0];assert row['coherent_kernel']==['global','grouped_global','shared'][mode]
            assert int(row['compiled_shared_tile_size'])==tile and int(row['boids'])==n
            row.update(configuration=name,collection_repeat=rep,sequence=seq)
            if writer is None:writer=csv.DictWriter(combined,fieldnames=list(row));writer.writeheader()
            writer.writerow(row);combined.flush()
            manifest['cases'].append({'sequence':seq,'configuration':name,'boids':n,'collection_repeat':rep,'started':started,'source_csv_sha256':hashlib.sha256(sample.read_bytes()).hexdigest()})
            if seq%10==0:print(f'MEASURED {seq}/{len(sequence)}',flush=True)
    manifest['collection_end']=time.strftime('%Y-%m-%dT%H:%M:%S%z')
    manifest['raw_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest['binaries']={name:hashlib.sha256((WORK/'binaries'/name/'cis5650_boids_benchmark.exe').read_bytes()).hexdigest() for name,_,_ in CONFIGS}
    sources=[ROOT/'CMakeLists.txt',*sorted((ROOT/'src').glob('*')),ROOT/'tests/grid_looping_validation.cu',ROOT/'tests/CMakeLists.txt']
    manifest['source_sha256']={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources if p.is_file()}
    (OUT/'collection.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    with zipfile.ZipFile(OUT/'source-snapshot.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sources:
            if p.is_file():z.write(p,p.relative_to(ROOT).as_posix())
    print('COLLECTION COMPLETE',flush=True)
if __name__=='__main__':
    {'prepare':prepare,'validate':validate,'measure':measure}[options.stage]()
