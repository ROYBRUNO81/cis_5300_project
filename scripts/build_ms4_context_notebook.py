"""Build notebooks/MS4_Ext3_Context_Attention.ipynb with code and data embedded.

    python scripts/build_ms4_context_notebook.py
"""
import base64
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = ['common.py', 'score.py', 'strong-baseline.py', 'ms3-retrieve.py', 'ms3-config.json',
         'ms4-context-prompts.py', 'ms4-cad.py', 'ms4-passage-use.py',
         'data/processed/dev.jsonl', 'data/processed/test.jsonl',
         'results/ms4/dev-ft-prefix-epoch-1-bm25-predictions.jsonl',
         'results/ms4/test-ft-prefix-epoch-1-bm25-predictions.jsonl']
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
# MS4 Extension 3: why is confidence low, and can we fix it?

System: **LoRA (ft-prefix/epoch-1) + BM25**. About 60-80 minutes on a T4, less on an L4.

| Section | Question | What it runs |
|---|---|---|
| 1 | Is **context** missing? | Same model with no passage, top 3, neighbors of the top passage, random passages, and an oracle passage |
| 2 | Can the model be pushed to **use** the passage? | Context-aware decoding, strength 0.5 (fixed in advance) |
| 3 | Does the model **use** the passage now? | Attention on the passage, and what changes when the passage is removed or swapped |

**Before running:** choose a GPU runtime, and sign in to the Google account that has
`MyDrive/contextcomplete-ms4/runs/ft-prefix/epoch-1`. Then choose *Run all*.
If it disconnects, choose *Run all* again. Finished work is saved on Drive and skipped.

**After running:** save the notebook with its outputs to `notebooks/`, then run locally:

```
python scripts/import_ms3_colab.py notebooks/MS4_Ext3_Context_Attention.ipynb --output results/ms4-context
python scripts/label_ms4_contexts.py dev        # Claude labels, blind to the condition
python scripts/analyze_ms4_context.py           # picks a fix on dev
python scripts/label_ms4_contexts.py test --only <chosen fix>
python scripts/analyze_ms4_context.py           # one test result for that fix
```

Test outputs are generated here but **not scored**, so the fix is chosen on dev only.
''')
code(f'''
from pathlib import Path
import base64, glob, io, json, os, shutil, subprocess, sys, zipfile
os.environ.update(USE_TF='0', USE_FLAX='0', TOKENIZERS_PARALLELISM='false', HF_ENDPOINT='https://huggingface.co')
print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout)
ROOT = Path('/content/contextcomplete-ms4-context')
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
RESULTS, PROMPTS = Path('results/ms4-context'), Path('runs/ms4-context')
target = DRIVE / RESULTS
target.mkdir(parents=True, exist_ok=True)
if not RESULTS.is_symlink():
    shutil.rmtree(RESULTS, ignore_errors=True)
    RESULTS.symlink_to(target)
print('Saving to', target)
''')
code('''
python('-m', 'pip', 'install', '-q', 'transformers==4.57.3', 'accelerate==1.11.0', 'peft==0.17.1',
       'rouge-score==0.1.2', 'bert-score==0.3.13')
from huggingface_hub import snapshot_download
from common import digest, read_jsonl
CONFIG = json.loads(Path('ms3-config.json').read_text())
GEN, EVAL = CONFIG['generator'], CONFIG['evaluation']
QWEN, SCORER = '.models/qwen', '.models/bertscore'
for repo, revision, folder, patterns in [
        (GEN['model'], GEN['revision'], QWEN, ['*.json', '*.safetensors', 'merges.txt']),
        (EVAL['bert_model'], EVAL['bert_revision'], SCORER, ['*.json', '*.safetensors', 'vocab.txt'])]:
    snapshot_download(repo, revision=revision, local_dir=folder, allow_patterns=patterns, token=False)
    Path(folder, 'download_manifest.json').write_text(json.dumps({'repo': repo, 'revision': revision}))

ADAPTER_SHA = '411c66dd2f1c5bc8c587cfe0e34aff4abd89424015acbf9f2d3adeb34fe7c696'
candidates = [DRIVE / 'runs/ft-prefix/epoch-1', DRIVE / 'runs/ms4/ft-prefix/epoch-1']
candidates += [Path(h).parent for h in glob.glob('/content/drive/MyDrive/**/adapter_model.safetensors', recursive=True)]
SOURCE = next((c for c in candidates if (c / 'adapter_model.safetensors').exists()
               and digest(c / 'adapter_model.safetensors') == ADAPTER_SHA), None)
if SOURCE is None:
    raise FileNotFoundError('The ft-prefix epoch-1 adapter (matching hash) is not on this Drive account.')
ADAPTER = Path('.models/adapter')  # a fixed local path, so a resumed run has the same settings
shutil.copytree(SOURCE, ADAPTER, dirs_exist_ok=True)
print('Adapter found:', SOURCE)

EXPECTED = {'dev': 'b2b30d259c317cbdcaa5297b68c3a384f98d8aaa92c86b60258e66661c12f66e',
            'test': '38e2aadfbd94529ae218e3d916e8f8a06b4711dbb96fcfcb330261f8beaced42'}
for split, sha in EXPECTED.items():
    python('ms4-context-prompts.py', '--inputs', f'data/processed/{split}.jsonl', '--output-dir', PROMPTS / split)
    assert digest(PROMPTS / split / 'bm25-inputs.jsonl') == sha, f'{split}: BM25 prompts differ from the saved run; stop and report'
print('BM25 prompts are identical to the saved system')
''')
markdown('''
## Check: does this machine reproduce the saved system?

Runs the saved system again on 20 dev examples. A few can differ because GPUs round differently.
If fewer than 15 match, stop here: the new outputs wouldn't be comparable with the saved ones.
''')
code('''
def generate(inputs, output):
    python('strong-baseline.py', '--inputs', inputs, '--output', output, '--model', QWEN, '--adapter', ADAPTER,
           '--device', 'cuda', '--resume', '--seed', GEN['seed'],
           '--max-input-tokens', GEN['max_input_tokens'], '--max-new-tokens', GEN['max_new_tokens'])

small = PROMPTS / 'check-inputs.jsonl'
small.write_text(''.join((PROMPTS / 'dev/bm25-inputs.jsonl').read_text().splitlines(True)[:20]))
check = PROMPTS / 'check-predictions.jsonl'
generate(small, check)
saved = {r['example_id']: r['prediction'] for r in read_jsonl('results/ms4/dev-ft-prefix-epoch-1-bm25-predictions.jsonl')}
same = sum(r['prediction'] == saved[r['example_id']] for r in read_jsonl(check))
Path(RESULTS, 'reproduction.json').write_text(json.dumps({'identical': same, 'n': 20}))
print(f'{same}/20 identical to the saved outputs')
assert same >= 15, 'This machine does not reproduce the saved system closely enough. Stop and report.'
''')
markdown('## 1. Generate with different context')
code('''
def score(condition):
    metrics = RESULTS / f'dev-{condition}-metrics.json'
    if not metrics.exists():
        python('score.py', '--gold', 'data/processed/dev.jsonl', '--predictions', RESULTS / f'dev-{condition}-predictions.jsonl',
               '--output', metrics, '--per-example', RESULTS / f'dev-{condition}-scores.jsonl',
               '--bert-model', SCORER, '--bert-layers', EVAL['bert_layers'], '--device', 'cuda')

# dev gets every control; test gets only what a real system could use, plus the inputs for agreement across passages
CONDITIONS = {'dev': ['none', 'top3', 'neighbors', 'random1', 'random3', 'oracle'],
              'test': ['none', 'top3', 'neighbors', 'random1']}
for split, conditions in CONDITIONS.items():
    for condition in conditions:
        print('=====', split, condition)
        generate(PROMPTS / split / f'{condition}-inputs.jsonl', RESULTS / f'{split}-{condition}-predictions.jsonl')
        if split == 'dev':
            score(condition)
for split in CONDITIONS:
    shutil.copy(PROMPTS / split / 'prompts.json', RESULTS / f'{split}-prompts.json')
''')
markdown('## 2. Context-aware decoding')
code('''
for split in ('dev', 'test'):
    python('ms4-cad.py', '--inputs', PROMPTS / split / 'bm25-inputs.jsonl', '--without', PROMPTS / split / 'none-inputs.jsonl',
           '--output', RESULTS / f'{split}-cad-predictions.jsonl', '--model', QWEN, '--adapter', ADAPTER, '--alpha', 0.5,
           '--max-input-tokens', GEN['max_input_tokens'], '--max-new-tokens', GEN['max_new_tokens'])
score('cad')
''')
markdown('## 3. Attention on the passage, and removing or swapping it')
code('''
for split in ('dev', 'test'):
    python('ms4-passage-use.py', '--prompts', PROMPTS / split, '--gold', f'data/processed/{split}.jsonl',
           '--predictions', f'results/ms4/{split}-ft-prefix-epoch-1-bm25-predictions.jsonl',
           '--model', QWEN, '--adapter', ADAPTER, '--output', RESULTS / f'{split}-passage-use.jsonl')
''')
markdown('''
## 4. Dev results and export

ROUGE-L here is only a first look, because it often rewards unacceptable text. The Claude labels decide.
**Save the notebook with outputs** after this cell finishes.
''')
code('''
import hashlib, textwrap
from IPython.display import display
from common import mean
for path in sorted(RESULTS.glob('dev-*-scores.jsonl')):
    rows = read_jsonl(path)
    print(f"{path.name[4:-13]:10} ROUGE-L {mean([r['rougeL_f1'] for r in rows]):.4f}  BERTScore {mean([r['bertscore_f1'] for r in rows]):.4f}")
expected = [f'{s}-{c}-predictions.jsonl' for s in CONDITIONS for c in CONDITIONS[s] + ['cad']] + ['dev-passage-use.jsonl', 'test-passage-use.jsonl']
missing = [n for n in expected if not (RESULTS / n).exists() or len(read_jsonl(RESULTS / n)) != 150]
assert not missing, f'Incomplete, run all cells again: {missing}'
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
    for path in sorted(RESULTS.iterdir()):
        if path.suffix in ('.json', '.jsonl'):
            archive.write(path, path.name)
data = buffer.getvalue()
display({'text/plain': 'MS3_ARCHIVE_BEGIN ' + hashlib.sha256(data).hexdigest() + '\\n'
         + '\\n'.join(textwrap.wrap(base64.b64encode(data).decode(), 120)) + '\\nMS3_ARCHIVE_END'}, raw=True)
''')
markdown('After saving the notebook, choose *Runtime > Disconnect and delete runtime* to free the GPU.')

notebook = {'cells': cells, 'metadata': {'accelerator': 'GPU', 'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
            'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
out = ROOT / 'notebooks/MS4_Ext3_Context_Attention.ipynb'
out.write_text(json.dumps(notebook, indent=1))
print(out, f'{out.stat().st_size / 1e6:.1f} MB')
