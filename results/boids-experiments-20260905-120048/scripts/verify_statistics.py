import collections,csv,hashlib,io,json,math,statistics,zipfile
from pathlib import Path
RUN=Path(__file__).resolve().parents[1]
def read_bytes(path):
    relative = path.relative_to(RUN).as_posix()
    archive_path = RUN/'raw/runs.zip'
    if relative.startswith('raw/runs/') and archive_path.is_file():
        with zipfile.ZipFile(archive_path) as archive:
            return archive.read(relative)
    return path.read_bytes()

def rows(path):
    with io.StringIO(read_bytes(path).decode('utf-8-sig'), newline='') as f:
        return list(csv.DictReader(f))
groups=collections.defaultdict(list)
raw_counts={}
for name,mode,count in [('A-headless.csv','headless',100),('A-visualized.csv','visualized',100),('B-headless.csv','headless',75)]:
    data=rows(RUN/'raw'/name); assert len(data)==count; raw_counts[name]=count
    for r in data:
        config='naive' if r['algorithm']=='naive' else r['algorithm'][0]+r['neighbor_cells']
        key=(mode,config,int(r['boids']),int(r['block_size']))
        groups[key].append(r)
assert len(groups)==55
summary=rows(RUN/'summary/summary.csv'); assert len(summary)==55
max_error=0
for r in summary:
    key=(r['mode'],r['configuration'],int(r['boids']),int(r['block_size']))
    raw=groups[key]; assert len(raw)==5 and {int(x['repeat']) for x in raw}==set(range(1,6))
    field='wall_ms_per_step' if r['mode']=='headless' else 'wall_ms_per_frame'
    values=[float(x[field]) for x in raw]
    expected={'median_wall_ms':statistics.median(values),'min_wall_ms':min(values),'max_wall_ms':max(values),'median_fps':statistics.median([1000/x for x in values]),'min_fps':min(1000/x for x in values),'max_fps':max(1000/x for x in values)}
    for field,value in expected.items():
        observed=float(r[field]); error=abs(observed-value)/max(abs(value),1e-30)
        max_error=max(max_error,error); assert error<1e-12,(key,field,observed,value)
    assert int(r['particle_blocks'])==math.ceil(int(r['boids'])/int(r['block_size']))
    assert int(r['grid_clear_blocks'])==math.ceil(int(r['grid_cell_count'])/int(r['block_size']))
index={(r['mode'],r['configuration'],int(r['boids']),int(r['block_size'])):r for r in summary}
speedups=rows(RUN/'summary/speedups.csv'); assert len(speedups)==44
for r in speedups:
    base=index[(r['mode'],r['baseline_configuration'],int(r['boids']),int(r['block_size']))]
    candidate=index[(r['mode'],r['candidate_configuration'],int(r['boids']),int(r['block_size']))]
    expected=float(base['median_wall_ms'])/float(candidate['median_wall_ms'])
    assert math.isclose(float(r['speedup']),expected,rel_tol=1e-12)
manifest=json.loads((RUN/'provenance/collection-manifest.json').read_text())
assert manifest['status']=='complete' and manifest['source_main_restored'] and manifest['original_build_configuration_restored']
for dataset in ['A-headless','A-visualized','B-headless']:
    source=[]
    for j in manifest['jobs']:
        if j['dataset']==dataset and j['status']=='complete':
            p=RUN/j['csv']; assert hashlib.sha256(read_bytes(p)).hexdigest()==j['csv_sha256']
            source.extend(rows(p))
    normalize=lambda r:json.dumps(r,sort_keys=True)
    assert collections.Counter(map(normalize,source))==collections.Counter(map(normalize,rows(RUN/'raw'/(dataset+'.csv'))))
accepted=[j for j in manifest['jobs'] if j['status']=='complete']
accepted.sort(key=lambda j:j['started_at'])
assert all(a['ended_at']<=b['started_at'] for a,b in zip(accepted,accepted[1:]))
check={'accepted_rows':sum(raw_counts.values()),'raw_counts':raw_counts,'configurations':len(groups),'speedup_comparisons':len(speedups),'maximum_relative_summary_error':max_error,'source_job_hashes_and_aggregate_rows_match':True,'accepted_job_intervals_do_not_overlap':True,'superseded_rows_preserved':sum(j['row_count'] for j in manifest['jobs'] if j['status']=='superseded'),'single_run_storage':'raw/runs.zip','all_checks_passed':True}
(RUN/'provenance/independent-numeric-check.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
print(json.dumps(check))
