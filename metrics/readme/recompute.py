"""Offline evaluation of unchanged saved README generations with official functions.
Run using .venv/Scripts/python.exe recompute.py. No model/API requests.
"""
import ast, csv, hashlib, json, math, os, pathlib, statistics, sys, time
import importlib.metadata
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge import Rouge
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from textstat import flesch_reading_ease
import re

SOURCE = pathlib.Path(__file__).resolve().parent
HERE = pathlib.Path(os.environ.get("README_RESULTS", "build/readme_metrics")).resolve()
HERE.mkdir(parents=True, exist_ok=True)
ROOT = pathlib.Path(os.environ["README_SOURCE"])
MODELS = ['mercury2-1', 'mercury2-2', 'mercury2-3', 'claude-sonnet-4.5']
NAMES = ['preprocess','calculate_bleu','calculate_rouge','calculate_cosine_similarity',
         'extract_sections','calculate_structural_similarity','information_retrieval_score',
         'code_readme_consistency','calculate_readability','evaluate_readme']
METRICS = ['bleu','rouge1','rouge2','rougel','cosine','structural','info_ret','code_cons','readability','weighted_total']
def sha(b): return hashlib.sha256(b).hexdigest()
def dump(name,obj): (HERE/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def write_csv(name,rows):
    if not rows: return
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def load_official():
    source=pathlib.Path(os.environ["README_EVALUATOR"]).read_text(encoding="utf-8")
    if sha(source.encode("utf-8")) != "26b21c9b52bd55e15f63cdd5bdcf176127ccf5314da1d06fcb70fd06729ca0da":
        raise ValueError("Use the evaluation script revision in official_source.json")
    nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in NAMES]
    assert {n.name for n in nodes} == set(NAMES)
    # Compile original AST nodes unchanged; do not import generation code or download datasets.
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'official_script_snapshot.py','exec'),globals())
    return sha(source.encode())
def aggregate(rows,keys):
    groups=defaultdict(list)
    for r in rows: groups[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,k),n=len(v),**{m:statistics.mean(r[m] for r in v) for m in METRICS}) for k,v in groups.items()]

def initialize_worker():
    # rouge 1.0.1 reconstructs LCS recursively; raise only the runtime limit.
    sys.setrecursionlimit(100000)
    nltk.data.path.insert(0,str(HERE/'nltk_data'))
    load_official()

def score_job(job):
    model,bucket,identity,r,fingerprint=job
    t=time.time()
    score=evaluate_readme(r['repo_readme'],r['generated_readme'],r['repo_content'])
    result={'model':model,'bucket':bucket,'sample_id':identity,'evaluation_fingerprint':fingerprint,
            'bleu':score['bleu'],'rouge1':score['rouge']['rouge-1'],'rouge2':score['rouge']['rouge-2'],
            'rougel':score['rouge']['rouge-l'],'cosine':score['cosine_similarity'],
            'structural':score['structural_similarity'],'info_ret':score['information_retrieval'],
            'code_cons':score['code_consistency'],'readability':score['readability'],
            'weighted_total':score['weighted_score'],'seconds':time.time()-t}
    assert all(math.isfinite(result[m]) for m in METRICS)
    return result

def main():
    started=time.time(); source_hash=load_official()
    runtime=json.loads((SOURCE/'runtime.json').read_text())
    for package,version in runtime['packages'].items():
        assert importlib.metadata.version(package)==version, f'Dependency version changed: {package}; use a new result directory'
    data_dir=HERE/'nltk_data'; nltk.data.path.insert(0,str(data_dir))
    for resource,location in [('punkt_tab','tokenizers/punkt_tab/english/'),('cmudict','corpora/cmudict')]:
        try: nltk.data.find(location)
        except LookupError: assert nltk.download(resource,download_dir=str(data_dir),quiet=True)
    files=[]; records=[]; sets={}; original_hashes={}
    for model in MODELS:
        identities={}
        for p in sorted((ROOT/model).glob('*_generated.json')):
            b=p.read_bytes(); files.append({'path':str(p),'sha256':sha(b)})
            for r in json.loads(b.decode('utf-8-sig')):
                identity=r['repo_name']+'@'+r['repo_commit']
                assert identity not in identities, (model,identity)
                assert not r.get('api_error') and r['generated_readme'].strip()
                assert isinstance(r['repo_content'],str) and r['repo_readme'].strip()
                hashes={k:sha(r[k].encode()) for k in ['repo_content','repo_readme']}
                identities[identity]=hashes
                records.append((model,p.stem.replace('_generated',''),identity,r))
        sets[model]=identities
    assert all(s==sets[MODELS[0]] for s in sets.values()), 'Repository sets/reference/source differ'
    assert len(records)==476 and len(sets[MODELS[0]])==119
    dump('input_manifest.json',{'files':files,'identities':sets,'official_sha256':source_hash})
    cache=HERE/'sample_scores.jsonl'; completed={}
    if cache.exists():
        for line in cache.read_text(encoding='utf-8').splitlines():
            r=json.loads(line);completed[(r['model'],r['sample_id'],r['evaluation_fingerprint'])]=r
    rows=[]; pending=[]
    for model,bucket,identity,r in records:
        fingerprint=sha((source_hash+r['repo_content']+r['repo_readme']+r['generated_readme']).encode())
        key=(model,identity,fingerprint)
        if key in completed: rows.append(completed[key])
        else: pending.append((model,bucket,identity,r,fingerprint))
    print(f'Resuming: {len(rows)} cached, {len(pending)} pending; exact official functions, 2 workers',flush=True)
    with cache.open('a',encoding='utf-8',buffering=1) as log, ProcessPoolExecutor(max_workers=2,initializer=initialize_worker) as pool:
        for result in pool.map(score_job,pending,chunksize=1):
            log.write(json.dumps(result,ensure_ascii=False)+'\n'); rows.append(result)
            print(f'{len(rows)}/476 {result["model"]} {result["bucket"]}',flush=True)
    rows.sort(key=lambda r:(MODELS.index(r['model']),r['bucket'],r['sample_id']))
    overall=aggregate(rows,['model']); buckets=aggregate(rows,['model','bucket'])
    write_csv('sample_scores.csv',rows); write_csv('overall_by_run.csv',overall); write_csv('buckets_by_run.csv',buckets)
    summary=[]
    for model in ['Mercury-2','Claude Sonnet 4.5']:
        selected=[r for r in overall if (r['model'].startswith('mercury') if model=='Mercury-2' else r['model'].startswith('claude'))]
        for m in METRICS:
            vals=[r[m] for r in selected]
            summary.append({'model':model,'metric':m,'n_repositories':119,'runs':len(vals),'mean':statistics.mean(vals),
                            'run_sample_sd':statistics.stdev(vals) if len(vals)>1 else None,'run_min':min(vals),'run_max':max(vals)})
    write_csv('model_summary.csv',summary)
    bucket_summary=[]
    for b in sorted({r['bucket'] for r in buckets}):
        for model,prefix in [('Mercury-2','mercury'),('Claude Sonnet 4.5','claude')]:
            selected=[r for r in buckets if r['bucket']==b and r['model'].startswith(prefix)]
            assert len({r['n'] for r in selected})==1
            for m in METRICS:
                vals=[r[m] for r in selected]
                bucket_summary.append({'model':model,'bucket':b,'n':selected[0]['n'],'metric':m,'mean':statistics.mean(vals),
                    'run_sample_sd':statistics.stdev(vals) if len(vals)>1 else None,'run_min':min(vals),'run_max':max(vals)})
    write_csv('bucket_summary.csv',bucket_summary)
    if not (ROOT/'benchmark_metrics_overall.csv').exists(): return
    old=list(csv.DictReader((ROOT/'benchmark_metrics_overall.csv').open(encoding='utf-8-sig')))
    compare=[]
    for s in summary:
        previous=[float(r['avg_'+s['metric']]) for r in old if (r['model'].startswith('mercury') if s['model']=='Mercury-2' else r['model'].startswith('claude'))]
        val=statistics.mean(previous)
        compare.append(dict(s,old_unrounded=val,delta=s['mean']-val))
    write_csv('comparison_with_previous.csv',compare)
    # Save original baselines as references, never overwrite the source folder.
    for name in ['benchmark_metrics_overall.csv','benchmark_metrics.csv','benchmark_readme_metrics.py','calc.py']:
        (HERE/('previous_'+name)).write_bytes((ROOT/name).read_bytes())
    assert all(sha(pathlib.Path(f['path']).read_bytes())==f['sha256'] for f in files)
    assert len(rows)==476 and all(r['n']==119 for r in overall)
    for run in overall:
        sub=[r for r in buckets if r['model']==run['model']]
        for m in METRICS: assert abs(sum(r['n']*r[m] for r in sub)/119-run[m])<1e-12
    dump('validation.json',{'samples':len(rows),'repositories_per_run':119,'runs':4,'generation_files':len(files),
        'identical_repository_reference_and_code_sets':True,'original_files_unchanged':True,'bucket_weighted_means_match':True,
        'scoring_failures':0,'readability_min':min(r['readability'] for r in rows),
        'readability_max':max(r['readability'] for r in rows),'elapsed_seconds':time.time()-started})
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__': main()
