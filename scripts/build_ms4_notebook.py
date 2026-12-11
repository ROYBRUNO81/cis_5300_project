"""Build notebooks/MS4_Ext1_LoRA_Finetune.ipynb with code and data embedded.

    python scripts/build_ms4_notebook.py
"""
import base64
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = ['common.py', 'score.py', 'strong-baseline.py', 'ms3-retrieve.py', 'ms3-config.json',
         'ms4-augment.py', 'ms4-finetune.py',
         'data/processed/train.jsonl', 'data/processed/dev.jsonl', 'data/processed/test.jsonl',
         'results/ms3-utility/dev-prefix-scores.jsonl', 'results/ms3-utility/dev-bm25-scores.jsonl',
         'results/ms3-utility/dev-bm25-predictions.jsonl.run.json',
         'results/ms3/test-bm25-default-scores.jsonl', 'results/strong-test-scores.jsonl']
cells = []


def markdown(text):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.strip().splitlines(True)})


def code(text):
    cells.append({'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
                  'source': text.strip().splitlines(True)})


buffer = io.BytesIO()
with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
    for name in FILES:
        archive.write(ROOT / name, name)
payload = base64.b64encode(buffer.getvalue()).decode()

markdown('''
# MS4: retrieval-aware LoRA fine-tuning and decoding sweep

Choose an **L4 or A100** Colab GPU (T4 works but trains in fp32 and is ~4x slower).
Every stage is resumable: re-running a cell skips finished outputs.

1. Build 6,781 training examples from the 237 training papers only (`ms4-augment.py`).
2. BM25 top-1 prompts for train, dev and test (same settings as MS3).
3. Train three LoRA adapters on Qwen2.5-1.5B Base: prefix-only data, BM25 data,
   and a 30% prefix-only / 70% BM25 mix.
4. Generate and score every adapter on **dev** with and without retrieval, plus a
   decoding sweep (repetition penalty, no-repeat n-grams) on frozen BM25.
5. After choosing by dev ROUGE-L, set `SELECTED` and run the **test** cell once.
6. Export results with the archive cell, save the notebook with outputs, then locally:
   `python scripts/import_ms3_colab.py notebooks/MS4_Ext1_LoRA_Finetune.ipynb --output results/ms4`
''')
code(f'''
from pathlib import Path
import base64, io, json, os, subprocess, sys, zipfile
os.environ.update(USE_TF='0', USE_FLAX='0', TOKENIZERS_PARALLELISM='false', HF_ENDPOINT='https://huggingface.co')
print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout)
ROOT = Path('/content/contextcomplete-ms4')
ROOT.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
zipfile.ZipFile(io.BytesIO(base64.b64decode('{payload}'))).extractall(ROOT)

def python(*args):
    # stream child output into the cell so long runs show progress
    process = subprocess.Popen([sys.executable, *map(str, args)], cwd=ROOT, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in process.stdout:
        print(line, end='', flush=True)
    if process.wait():
        raise subprocess.CalledProcessError(process.returncode, args)
''')
code('''
python('-m', 'pip', 'install', '-q', 'transformers==4.57.3', 'accelerate==1.11.0', 'peft==0.17.1',
       'rouge-score==0.1.2', 'bert-score==0.3.13')
from huggingface_hub import snapshot_download
from common import digest, read_jsonl, write_json
CONFIG = json.loads(Path('ms3-config.json').read_text())
GEN, EVAL = CONFIG['generator'], CONFIG['evaluation']
QWEN, SCORER = '.models/qwen', '.models/bertscore'
for repo, revision, folder, patterns in [
        (GEN['model'], GEN['revision'], QWEN, ['*.json', '*.safetensors', 'merges.txt']),
        (EVAL['bert_model'], EVAL['bert_revision'], SCORER, ['*.json', '*.safetensors', 'vocab.txt'])]:
    snapshot_download(repo, revision=revision, local_dir=folder, allow_patterns=patterns, token=False)
    Path(folder, 'download_manifest.json').write_text(json.dumps({'repo': repo, 'revision': revision}))
RESULTS, WORK = Path('results/ms4'), Path('runs/ms4')
# Keep adapters, checkpoints and results on Google Drive when it can be mounted, so a
# recycled Colab machine loses nothing; training resumes from the last 20-step checkpoint.
try:
    from google.colab import drive
    drive.mount('/content/drive')
    persist = Path('/content/drive/MyDrive/contextcomplete-ms4')
    for local, name in [(RESULTS, 'results'), (WORK, 'runs')]:
        (persist / name).mkdir(parents=True, exist_ok=True)
        if not local.is_symlink():
            local.parent.mkdir(parents=True, exist_ok=True)
            if local.exists():
                subprocess.run(['cp', '-rn', f'{local}/.', str(persist / name)], check=True)
                subprocess.run(['rm', '-rf', str(local)], check=True)
            local.symlink_to(persist / name)
    print('Saving to Google Drive:', persist)
except Exception as error:
    print('Drive not mounted; files live only on this Colab machine:', error)
RESULTS.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)
''')
markdown('## 1-2. Augmented training data and BM25 prompts')
code('''
AUG = Path('data/ms4/train-augmented.jsonl')
if not AUG.exists():
    python('ms4-augment.py', '--train', 'data/processed/train.jsonl', '--output', AUG, '--include-original')
PROMPTS = {}
for split, source in [('train', AUG), ('dev', 'data/processed/dev.jsonl'), ('test', 'data/processed/test.jsonl')]:
    PROMPTS[split] = WORK / f'{split}-bm25-inputs.jsonl'
    if not PROMPTS[split].exists():
        python('ms3-retrieve.py', '--inputs', source, '--output', PROMPTS[split], '--method', 'bm25',
               '--top-k', 1, '--context-tokens', CONFIG['context_tokens'],
               '--max-input-tokens', GEN['max_input_tokens'], '--k1', CONFIG['bm25']['k1'], '--b', CONFIG['bm25']['b'])
old = json.loads(Path('results/ms3-utility/dev-bm25-predictions.jsonl.run.json').read_text())['inputs_sha256']
print('dev BM25 prompts identical to MS3:', digest(PROMPTS['dev']) == old)
''')
markdown('''## 3. Train each adapter, evaluate it on dev, and export right away
Every adapter is finished end to end before the next starts. After each one, an archive of all results so far
is printed (the importer uses the newest), and the epoch-1 adapter is evaluated as soon as it exists.
If the session dies, **save the notebook** and import: finished adapters are not lost.
Training prints `eta_minutes` every 5 steps and checkpoints every 20 steps (resumable on re-run).''')
code('''
import hashlib, textwrap, torch
from IPython.display import display

def run(label, split, inputs, *extra):
    predictions = RESULTS / f'{split}-{label}-predictions.jsonl'
    metrics = RESULTS / f'{split}-{label}-metrics.json'
    if not metrics.exists():
        python('strong-baseline.py', '--inputs', inputs, '--output', predictions, '--model', QWEN,
               '--device', 'cuda', '--resume', '--seed', GEN['seed'],
               '--max-input-tokens', GEN['max_input_tokens'], '--max-new-tokens', GEN['max_new_tokens'], *extra)
        python('score.py', '--gold', f'data/processed/{split}.jsonl', '--predictions', predictions,
               '--output', metrics, '--bert-model', SCORER, '--bert-layers', EVAL['bert_layers'],
               '--device', 'cuda', '--per-example', RESULTS / f'{split}-{label}-scores.jsonl')
    m = json.loads(metrics.read_text())
    print(f"{split} {label}: ROUGE-L {m['rougeL_f1']:.4f}  BERTScore {m['bertscore_f1']:.4f}", flush=True)
    return m

def export():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(RESULTS.iterdir()):
            if path.suffix in ('.json', '.jsonl', '.csv'):
                archive.write(path, path.name)
    data = buffer.getvalue()
    (ROOT / 'ms4-results.zip').write_bytes(data)
    display({'text/plain': 'MS3_ARCHIVE_BEGIN ' + hashlib.sha256(data).hexdigest() + '\\n'
             + '\\n'.join(textwrap.wrap(base64.b64encode(data).decode(), 120)) + '\\nMS3_ARCHIVE_END'}, raw=True)

DEV_PREFIX = 'data/processed/dev.jsonl'
EPOCHS = 2  # epoch-1 is saved and evaluated too, so the 2-epoch run also gives the epoch sweep
ADAPTERS = {'ft-mix': 0.3, 'ft-bm25': 0.0, 'ft-prefix': 1.0}  # most informative first
print('GPU bf16:', torch.cuda.is_bf16_supported())
''')
code('''
dev = {}
for name, fraction in ADAPTERS.items():
    out = WORK / name
    train = ['ms4-finetune.py', '--prompts', PROMPTS['train'], '--gold', AUG, '--output', out,
             '--model', QWEN, '--epochs', EPOCHS, '--prefix-only-fraction', fraction, '--save-every-epoch']
    if not (out / 'adapter_model.safetensors').exists():
        if not (out / 'epoch-1').exists():
            python(*train, '--stop-after-epoch', 1)  # pause after epoch 1 to bank its results
        dev[f'{name}-epoch-1+bm25'] = run(f'{name}-epoch-1-bm25', 'dev', PROMPTS['dev'], '--adapter', out / 'epoch-1')
        export()
        python(*train)  # resumes from the checkpoint and finishes epoch 2
    log = json.loads((out / 'training.json').read_text())
    write_json(RESULTS / f'{name}-training.json', log)
    print(name, 'final loss', log['log'][-1], flush=True)
    for epoch_dir in sorted(out.glob('epoch-*')):  # epoch sweep, BM25 condition only
        dev[f'{name}-{epoch_dir.name}+bm25'] = run(f'{name}-{epoch_dir.name}-bm25', 'dev', PROMPTS['dev'],
                                                   '--adapter', epoch_dir)
    dev[f'{name}+bm25'] = run(f'{name}-bm25', 'dev', PROMPTS['dev'], '--adapter', out)
    dev[f'{name}+prefix'] = run(f'{name}-prefix', 'dev', DEV_PREFIX, '--adapter', out)
    export()
''')
markdown('## 4. Decoding sweep on the frozen model (≈5 min per setting)')
code('''
for penalty in [1.1, 1.2]:
    dev[f'frozen+bm25+rep{penalty}'] = run(f'frozen-bm25-rep{penalty}', 'dev', PROMPTS['dev'],
                                           '--repetition-penalty', penalty)
dev['frozen+bm25+norepeat3'] = run('frozen-bm25-norepeat3', 'dev', PROMPTS['dev'], '--no-repeat-ngram-size', 3)
export()
''')
code('''
import random
from collections import defaultdict
gold = {r['example_id']: r for r in read_jsonl(DEV_PREFIX)}
papers = defaultdict(list)
for eid, r in gold.items():
    papers[r['paper_id']].append(eid)

def by_id(path):
    return {r['example_id']: r for r in read_jsonl(path)}

def paired(a, b, metric, ids_by_paper, iterations=2000):
    keys = sorted(ids_by_paper)
    delta = {e: b[e][metric] - a[e][metric] for e in a}
    rng, draws = random.Random(5300), []
    for _ in range(iterations):
        sample = [e for p in (rng.choice(keys) for _ in keys) for e in ids_by_paper[p]]
        draws.append(sum(delta[e] for e in sample) / len(sample))
    draws.sort()
    return {'mean': sum(delta.values()) / len(delta), 'ci95': [draws[49], draws[1949]]}

reference = {'frozen+prefix': by_id('results/ms3-utility/dev-prefix-scores.jsonl'),
             'frozen+bm25': by_id('results/ms3-utility/dev-bm25-scores.jsonl')}
table = {}
for path in sorted(RESULTS.glob('dev-*-scores.jsonl')):
    label = path.name[4:-len('-scores.jsonl')]
    scores = by_id(path)
    row = {m: sum(s[m] for s in scores.values()) / len(scores) for m in ('rougeL_f1', 'bertscore_f1')}
    for ref, ref_scores in reference.items():
        row[f'vs_{ref}'] = {m: paired(ref_scores, scores, m, papers) for m in ('rougeL_f1', 'bertscore_f1')}
    table[label] = row
write_json(RESULTS / 'dev-summary.json', table)
for label, row in sorted(table.items(), key=lambda kv: -kv[1]['rougeL_f1']):
    d = row['vs_frozen+bm25']['rougeL_f1']
    print(f"{label:32s} R-L {row['rougeL_f1']:.4f}  BS {row['bertscore_f1']:.4f}  "
          f"ΔR-L vs frozen BM25 {d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]")
''')
markdown('''
## 5. Test (run once, after choosing on dev)

Set `SELECTED` to the best dev adapter. The cell evaluates it with and without
BM25 so the 2x2 (fine-tuning x retrieval) table is complete on test.
''')
code('''
# Pre-registered rule: highest dev ROUGE-L among fine-tuned configurations (an adapter or 'adapter/epoch-N').
SELECTED = None  # e.g. 'ft-mix' or 'ft-prefix/epoch-1'
assert SELECTED and (WORK / SELECTED / 'adapter_model.safetensors').exists(), 'Choose SELECTED from the dev table first.'
LABEL = SELECTED.replace('/', '-')
write_json(RESULTS / 'test-selection.json', {'selected': SELECTED, 'criterion': 'dev rougeL_f1, chosen before any test run',
                                              'dev': {k: v for k, v in table.items() if k.startswith(LABEL)}})
adapter = ['--adapter', WORK / SELECTED]
run(f'{LABEL}-prefix', 'test', 'data/processed/test.jsonl', *adapter)
run(f'{LABEL}-bm25', 'test', PROMPTS['test'], *adapter)
test_gold = {r['example_id']: r for r in read_jsonl('data/processed/test.jsonl')}
test_papers = defaultdict(list)
for eid, r in test_gold.items():
    test_papers[r['paper_id']].append(eid)
frozen = {'frozen+prefix': by_id('results/strong-test-scores.jsonl'),
          'frozen+bm25': by_id('results/ms3/test-bm25-default-scores.jsonl')}
test_table = {}
for cond in ('prefix', 'bm25'):
    scores = by_id(RESULTS / f'test-{LABEL}-{cond}-scores.jsonl')
    test_table[f'{LABEL}+{cond}'] = {
        **{m: sum(s[m] for s in scores.values()) / len(scores) for m in ('rougeL_f1', 'bertscore_f1')},
        **{f'vs_{k}': {m: paired(v, scores, m, test_papers) for m in ('rougeL_f1', 'bertscore_f1')}
           for k, v in frozen.items()}}
write_json(RESULTS / 'test-summary.json', test_table)
print(json.dumps(test_table, indent=1))
''')
markdown('## 6. Export results (then save the notebook with outputs)')
code('export()')
code('''
# run manually after saving the notebook with outputs
from google.colab import runtime
runtime.unassign()
''')

notebook = {'cells': cells, 'metadata': {'accelerator': 'GPU', 'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
            'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
out = ROOT / 'notebooks' / 'MS4_Ext1_LoRA_Finetune.ipynb'
out.write_text(json.dumps(notebook, indent=1))
print(out, f'{out.stat().st_size / 1e6:.1f} MB')
