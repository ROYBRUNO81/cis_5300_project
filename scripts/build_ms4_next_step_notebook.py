"""Build notebooks/MS4_Ext4_Next_Step.ipynb with code and data embedded.

    python scripts/build_ms4_next_step_notebook.py
"""
import base64
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = ['common.py', 'strong-baseline.py', 'ms3-retrieve.py', 'ms3-config.json', 'ms4-next-step.py', 'ms4-context-prompts.py',
         'data/processed/dev.jsonl', 'data/processed/test.jsonl',
         'results/ms4/dev-ft-prefix-epoch-1-bm25-predictions.jsonl', 'results/ms4/test-ft-prefix-epoch-1-bm25-predictions.jsonl']
cells = []


def add(kind, text):
    cell = {'cell_type': kind, 'id': f'cell-{len(cells)}', 'metadata': {}, 'source': text.strip().splitlines(True)}
    cells.append(cell if kind == 'markdown' else {**cell, 'execution_count': None, 'outputs': []})


buffer = io.BytesIO()
with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
    for name in FILES:
        archive.write(ROOT / name, name)
payload = base64.b64encode(buffer.getvalue()).decode()

add('markdown', '''
# MS4 Extension 4: does predicting in steps help?

Our suggestions start well and then drift. Here 10 words are already written, and the same system
(**LoRA ft-prefix/epoch-1 + BM25**) predicts the **next 10**. We change one thing at a time:

| Arm | Words already written | Passage |
|---|---|---|
| `own-once` | The system's own first 10 | Original |
| `own-again` | The system's own first 10 | **New search** |
| `author-once` | **The author's** first 10 | Original |
| `author-again` | **The author's** first 10 | **New search** |
| `author20-once` | **The author's** first 20 (one step later) | Original |

- **New search** tests active retrieval (FLARE, RepoCoder): the query is the 10 words just written plus a draft of the next 10.
- **The author's words** simulate a writer who fixes each suggestion before asking for more. This is a best case.

**Before running:** choose a GPU runtime (T4 is enough), and sign in to the Google account that has
`MyDrive/contextcomplete-ms4/runs/ft-prefix/epoch-1`. Then choose *Run all*.
If it disconnects, choose *Run all* again. Finished work is saved on Drive and skipped.

**After running:** save the notebook with its outputs to `notebooks/`, then run locally:

```
python scripts/import_ms3_colab.py notebooks/MS4_Ext4_Next_Step.ipynb --output results/ms4-next-step
python scripts/label_ms4_next_step.py dev
python scripts/analyze_ms4_next_step.py          # says whether the new search goes on to test
python scripts/label_ms4_next_step.py test       # add --again only if dev says so
python scripts/analyze_ms4_next_step.py
```
''')
add('code', f'''
from pathlib import Path
import base64, glob, io, json, os, shutil, subprocess, sys, zipfile
os.environ.update(USE_TF='0', USE_FLAX='0', TOKENIZERS_PARALLELISM='false', HF_ENDPOINT='https://huggingface.co')
print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout)
ROOT = Path('/content/contextcomplete-ms4-next-step')
ROOT.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
zipfile.ZipFile(io.BytesIO(base64.b64decode('{payload}'))).extractall(ROOT)

def python(*args):
    process = subprocess.Popen([sys.executable, *map(str, args)], cwd=ROOT, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in process.stdout:
        print(line, end='', flush=True)
    if process.wait():
        raise subprocess.CalledProcessError(process.returncode, args)

from google.colab import drive
drive.mount('/content/drive')
DRIVE = Path('/content/drive/MyDrive/contextcomplete-ms4')
RESULTS, PROMPTS = Path('results/ms4-next-step'), Path('runs/ms4-next-step')
target = DRIVE / RESULTS
target.mkdir(parents=True, exist_ok=True)
if not RESULTS.is_symlink():
    shutil.rmtree(RESULTS, ignore_errors=True)
    RESULTS.symlink_to(target)
print('Saving to', target)
''')
add('code', '''
python('-m', 'pip', 'install', '-q', 'transformers==4.57.3', 'accelerate==1.11.0', 'peft==0.17.1')
from huggingface_hub import snapshot_download
from common import digest, read_jsonl
GEN = json.loads(Path('ms3-config.json').read_text())['generator']
QWEN = '.models/qwen'
snapshot_download(GEN['model'], revision=GEN['revision'], local_dir=QWEN, token=False,
                  allow_patterns=['*.json', '*.safetensors', 'merges.txt'])
Path(QWEN, 'download_manifest.json').write_text(json.dumps({'repo': GEN['model'], 'revision': GEN['revision']}))

ADAPTER_SHA = '411c66dd2f1c5bc8c587cfe0e34aff4abd89424015acbf9f2d3adeb34fe7c696'
matches = lambda c: (c / 'adapter_model.safetensors').exists() and digest(c / 'adapter_model.safetensors') == ADAPTER_SHA
SOURCE = next((c for c in (DRIVE / 'runs/ft-prefix/epoch-1', DRIVE / 'runs/ms4/ft-prefix/epoch-1') if matches(c)), None)
if SOURCE is None:
    found = glob.glob('/content/drive/MyDrive/**/adapter_model.safetensors', recursive=True)
    SOURCE = next((Path(h).parent for h in found if matches(Path(h).parent)), None)
if SOURCE is None:
    raise FileNotFoundError('The ft-prefix epoch-1 adapter (matching hash) is not on this Drive account.')
ADAPTER = Path('.models/adapter')  # a fixed local path, so a resumed run has the same settings
shutil.copytree(SOURCE, ADAPTER, dirs_exist_ok=True)
print('Adapter found:', SOURCE)
''')
add('markdown', '''
## Check: does this machine reproduce the saved system?

Runs the saved system again on 20 dev examples. A few can differ because GPUs round differently.
If fewer than 15 match, it stops: the new outputs wouldn't be comparable with the saved ones.
''')
add('code', '''
def generate(inputs, output):
    python('strong-baseline.py', '--inputs', inputs, '--output', output, '--model', QWEN, '--adapter', ADAPTER,
           '--device', 'cuda', '--resume', '--seed', GEN['seed'],
           '--max-input-tokens', GEN['max_input_tokens'], '--max-new-tokens', GEN['max_new_tokens'])

python('ms4-context-prompts.py', '--inputs', 'data/processed/dev.jsonl', '--output-dir', PROMPTS / 'check')
assert digest(PROMPTS / 'check/bm25-inputs.jsonl') == 'b2b30d259c317cbdcaa5297b68c3a384f98d8aaa92c86b60258e66661c12f66e', \\
    'BM25 prompts differ from the saved run. Stop and report.'
small, check = PROMPTS / 'check-inputs.jsonl', PROMPTS / 'check-predictions.jsonl'
small.write_text(''.join((PROMPTS / 'check/bm25-inputs.jsonl').read_text().splitlines(True)[:20]))
generate(small, check)
saved = {r['example_id']: r['prediction'] for r in read_jsonl('results/ms4/dev-ft-prefix-epoch-1-bm25-predictions.jsonl')}
same = sum(r['prediction'] == saved[r['example_id']] for r in read_jsonl(check))
Path(RESULTS, 'reproduction.json').write_text(json.dumps({'identical': same, 'n': 20}))
print(f'{same}/20 identical to the saved outputs')
assert same >= 15, 'This machine does not reproduce the saved system closely enough. Stop and report.'
''')
add('markdown', '## Predict the next 10 words in each arm')
add('code', '''
ARMS = ['own-once', 'own-again', 'author-once', 'author-again', 'author20-once']  # each "once" runs before its "again"
for split in ('dev', 'test'):
    for arm in ARMS:
        print('=====', split, arm)
        drafts = ['--drafts', RESULTS / f"{split}-{arm.replace('again', 'once')}-predictions.jsonl"] if arm.endswith('again') else []
        python('ms4-next-step.py', '--split', split, '--arm', arm, '--output-dir', PROMPTS, '--tokenizer', QWEN, *drafts)
        shutil.copy(PROMPTS / f'{split}-{arm}-steps.jsonl', RESULTS)
        generate(PROMPTS / f'{split}-{arm}-inputs.jsonl', RESULTS / f'{split}-{arm}-predictions.jsonl')
''')
add('markdown', '''
## Checks, examples and export

Plain continuation should almost always repeat words 11-20 of the saved suggestion. That confirms that steps alone change nothing.
Only dev examples are shown, and no quality score is computed here: the labels decide.
**Save the notebook with outputs** after this cell finishes.
''')
add('code', '''
import hashlib, textwrap
from IPython.display import display
load = lambda split, arm, kind: {r['example_id']: r for r in read_jsonl(RESULTS / f'{split}-{arm}-{kind}.jsonl')}
for split in ('dev', 'test'):
    n = len(load(split, 'own-once', 'steps'))
    for arm in ARMS:
        assert len(load(split, arm, 'predictions')) == len(load(split, arm, 'steps')) == n, f'Incomplete, run all cells again: {split} {arm}'
    old = {r['example_id']: r['prediction'] for r in read_jsonl(f'results/ms4/{split}-ft-prefix-epoch-1-bm25-predictions.jsonl')}
    own = load(split, 'own-once', 'predictions')
    print(f"{split}: {n} requests; plain continuation repeats the saved words 11-20 in {sum(own[e]['prediction'].split() == old[e].split()[10:20] for e in own)}")
    for who in ('own', 'author'):
        a, b = load(split, who + '-once', 'steps'), load(split, who + '-again', 'steps')
        print(f"  {who}: the new search changes the passage in {sum(a[e]['passage'] != b[e]['passage'] for e in a)}")
for e in list(load('dev', 'own-once', 'steps'))[:3]:
    print('\\n' + e)
    for arm in ARMS:
        print(f"  {arm:14} {load('dev', arm, 'steps')[e]['written'][-60:]} >> {load('dev', arm, 'predictions')[e]['prediction']}")
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
    for path in sorted(RESULTS.iterdir()):
        if path.suffix in ('.json', '.jsonl'):
            archive.write(path, path.name)
data = buffer.getvalue()
display({'text/plain': 'MS3_ARCHIVE_BEGIN ' + hashlib.sha256(data).hexdigest() + '\\n'
         + '\\n'.join(textwrap.wrap(base64.b64encode(data).decode(), 120)) + '\\nMS3_ARCHIVE_END'}, raw=True)
''')
add('markdown', 'After saving the notebook, choose *Runtime > Disconnect and delete runtime* to free the GPU.')

notebook = {'cells': cells, 'metadata': {'accelerator': 'GPU', 'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
            'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
out = ROOT / 'notebooks/MS4_Ext4_Next_Step.ipynb'
if out.exists() and any(c.get('outputs') for c in json.loads(out.read_text())['cells']):
    raise SystemExit(f'{out} has saved outputs; move it before rebuilding')
out.write_text(json.dumps(notebook, indent=1))
for c in cells:
    if c['cell_type'] == 'code':
        compile(''.join(c['source']), c['id'], 'exec')
print(out, f'{out.stat().st_size / 1e6:.1f} MB')
