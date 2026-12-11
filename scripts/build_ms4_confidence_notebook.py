"""Build notebooks/MS4_Ext2_Confidence.ipynb (Extension 2) with code and data embedded.

    python scripts/build_ms4_confidence_notebook.py
"""
import base64
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = ['common.py', 'score.py', 'strong-baseline.py', 'ms3-retrieve.py', 'ms3-config.json',
         'ms4-confidence-features.py', 'ms4-confidence-eval.py',
         'data/processed/train.jsonl', 'data/processed/dev.jsonl', 'data/processed/test.jsonl',
         'results/ms3-utility/dev-bm25-predictions.jsonl', 'results/ms3-utility/dev-bm25-scores.jsonl',
         'results/ms3-utility/dev-bm25-predictions.jsonl.run.json',
         'results/ms3/test-bm25-default-predictions.jsonl', 'results/ms3/test-bm25-default-scores.jsonl',
         'results/ms3/test-bm25-default-predictions.jsonl.run.json',
         'results/ms4-confidence/dev-annotation.csv']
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
# MS4 Extension 2: confidence for scientific autocomplete

The system is frozen Qwen2.5-1.5B with BM25 top-1, using the MS3 dev and test predictions unchanged.
Each suggestion gets these signals:
(i) token probability, (ii) NLI entailment and contradiction against the retrieved passage and prefix,
(iii) a learned quality predictor, and P(True) self-evaluation.

1. Generate BM25 suggestions on the **train** papers (~30 min) to train the learned predictor.
2. Extract features for train, dev and test (~15 min).
3. Evaluate with AUROC, Spearman, selective-prediction curves and ECE, using paper-bootstrap CIs.
   Human `acceptable` labels in `dev-annotation.csv` are used when they are filled in.
   Re-run only the last cell after adding labels.
4. Export, save with outputs, then locally:
   `python scripts/import_ms3_colab.py notebooks/MS4_Ext2_Confidence.ipynb --output results/ms4-confidence`
''')
code(f'''
from pathlib import Path
import base64, io, json, os, subprocess, sys, zipfile
os.environ.update(USE_TF='0', USE_FLAX='0', TOKENIZERS_PARALLELISM='false', HF_ENDPOINT='https://huggingface.co')
print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout)
ROOT = Path('/content/contextcomplete-ms4-confidence')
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
''')
code('''
python('-m', 'pip', 'install', '-q', 'transformers==4.57.3', 'accelerate==1.11.0', 'sentencepiece',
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
RESULTS, WORK = Path('results/ms4-confidence'), Path('runs/ms4-confidence')
WORK.mkdir(parents=True, exist_ok=True)
''')
markdown('## 1. BM25 prompts for all splits; frozen BM25 suggestions on train papers')
code('''
PROMPTS = {}
for split in ('train', 'dev', 'test'):
    PROMPTS[split] = WORK / f'{split}-bm25-inputs.jsonl'
    if not PROMPTS[split].exists():
        python('ms3-retrieve.py', '--inputs', f'data/processed/{split}.jsonl', '--output', PROMPTS[split],
               '--method', 'bm25', '--top-k', 1, '--context-tokens', CONFIG['context_tokens'],
               '--max-input-tokens', GEN['max_input_tokens'], '--k1', CONFIG['bm25']['k1'], '--b', CONFIG['bm25']['b'])
for split, run_file in [('dev', 'results/ms3-utility/dev-bm25-predictions.jsonl.run.json'),
                        ('test', 'results/ms3/test-bm25-default-predictions.jsonl.run.json')]:
    same = digest(PROMPTS[split]) == json.loads(Path(run_file).read_text())['inputs_sha256']
    print(split, 'prompts identical to the saved MS3 run:', same)
    assert same, 'prompts differ from those that produced the saved predictions'

PREDICTIONS = {'train': WORK / 'train-bm25-predictions.jsonl',
               'dev': Path('results/ms3-utility/dev-bm25-predictions.jsonl'),
               'test': Path('results/ms3/test-bm25-default-predictions.jsonl')}
SCORES = {'train': WORK / 'train-bm25-scores.jsonl',
          'dev': Path('results/ms3-utility/dev-bm25-scores.jsonl'),
          'test': Path('results/ms3/test-bm25-default-scores.jsonl')}
python('strong-baseline.py', '--inputs', PROMPTS['train'], '--output', PREDICTIONS['train'], '--model', QWEN,
       '--device', 'cuda', '--resume', '--seed', GEN['seed'], '--max-input-tokens', GEN['max_input_tokens'],
       '--max-new-tokens', GEN['max_new_tokens'])
if not SCORES['train'].exists():
    python('score.py', '--gold', 'data/processed/train.jsonl', '--predictions', PREDICTIONS['train'],
           '--output', WORK / 'train-bm25-metrics.json', '--per-example', SCORES['train'],
           '--bert-model', SCORER, '--bert-layers', EVAL['bert_layers'], '--device', 'cuda')
''')
markdown('## 2. Confidence features')
code('''
for split in ('train', 'dev', 'test'):
    out = RESULTS / f'{split}-features.jsonl'
    if not out.exists():
        python('ms4-confidence-features.py', '--prompts', PROMPTS[split], '--gold', f'data/processed/{split}.jsonl',
               '--predictions', PREDICTIONS[split], '--model', QWEN, '--output', out)
''')
markdown('## 3. Evaluate (re-run after filling `acceptable` labels)')
code('''
python('ms4-confidence-eval.py', '--features-dir', RESULTS,
       '--scores', *(f'{s}={SCORES[s]}' for s in ('train', 'dev', 'test')),
       '--labels', RESULTS / 'dev-annotation.csv', '--output', RESULTS / 'summary.json')
''')
markdown('## 4. Export results, then save the notebook with outputs')
code('''
import hashlib, textwrap, shutil
from IPython.display import display
shutil.copy(PREDICTIONS['train'], RESULTS / 'train-bm25-predictions.jsonl')
shutil.copy(SCORES['train'], RESULTS / 'train-bm25-scores.jsonl')
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
    for path in sorted(RESULTS.iterdir()):
        if path.suffix in ('.json', '.jsonl') :
            archive.write(path, path.name)
data = buffer.getvalue()
display({'text/plain': 'MS3_ARCHIVE_BEGIN ' + hashlib.sha256(data).hexdigest() + '\\n'
         + '\\n'.join(textwrap.wrap(base64.b64encode(data).decode(), 120)) + '\\nMS3_ARCHIVE_END'}, raw=True)
''')
code('''
# run manually after saving the notebook with outputs
from google.colab import runtime
runtime.unassign()
''')

notebook = {'cells': cells, 'metadata': {'accelerator': 'GPU', 'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
            'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
out = ROOT / 'notebooks' / 'MS4_Ext2_Confidence.ipynb'
out.write_text(json.dumps(notebook, indent=1))
print(out, f'{out.stat().st_size / 1e6:.1f} MB')
