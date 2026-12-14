"""Build notebooks/MS4_Ext2b_LowConfidence.ipynb with code and data embedded.

    python scripts/build_ms4_lowconf_notebook.py
"""
import base64
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = ['common.py', 'score.py', 'ms3-retrieve.py', 'ms3-config.json', 'generate-7b.py',
         'ms4-sample.py', 'ms4-probe-features.py', 'ms4-lowconf-eval.py',
         'data/processed/train.jsonl', 'data/processed/dev.jsonl', 'data/processed/test.jsonl',
         # primary system: LoRA ft-prefix/epoch-1 + BM25 (MS4 Extension 1)
         'results/ms4/dev-ft-prefix-epoch-1-bm25-predictions.jsonl', 'results/ms4/dev-ft-prefix-epoch-1-bm25-scores.jsonl',
         'results/ms4/test-ft-prefix-epoch-1-bm25-predictions.jsonl', 'results/ms4/test-ft-prefix-epoch-1-bm25-scores.jsonl',
         # 7B + BM25 on dev (MS3), same prompts
         'results/ms3-generator-7b/dev-7b-bm25-predictions.jsonl', 'results/ms3-generator-7b/dev-7b-bm25-scores.jsonl',
         'results/ms3-generator-7b/dev-7b-bm25-predictions.jsonl.run.json',
         # frozen BM25 system used by Extension 2 (probe comparison)
         'results/ms4-confidence/train-bm25-predictions.jsonl', 'results/ms4-confidence/train-bm25-scores.jsonl',
         'results/ms4-confidence/per-example.json',
         'results/ms3-utility/dev-bm25-predictions.jsonl', 'results/ms3-utility/dev-bm25-scores.jsonl',
         'results/ms3/test-bm25-default-predictions.jsonl', 'results/ms3/test-bm25-default-scores.jsonl']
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
# MS4 Extension 2b: acting on low-confidence suggestions

Primary system: **LoRA (ft-prefix/epoch-1) + BM25**, the selected MS4 system.
Extension 2 showed that token probability is a usable but weak quality signal. This notebook
tests what to **do** with low-confidence suggestions, plus two stronger confidence signals.

1. **Cascade to Qwen2.5-7B + BM25 (pre-registered main result, ~15 min).** When the primary's
   mean token probability is below the dev 20th percentile, use the 7B output instead.
   On dev this gave +0.0071 ROUGE-L [+0.0004, +0.0149] while sending only 20% of examples to the 7B.
   The rule and threshold are fixed from dev. This run only adds the 7B **test** outputs.
2. **Sampling: consistency confidence and MBR (~30 min).** 8 samples per prompt from the primary system.
   Consistency is the agreement between greedy and samples (CoCoA, NeurIPS 2025).
   MBR chooses the candidate that agrees most with the others.
3. **Hidden-state probe (~15 min).** A linear probe on the 1.5B's hidden states, trained on train
   papers and compared to Extension 2's signals on the same frozen BM25 system.
4. Export, save the notebook with outputs, then locally:
   `python scripts/import_ms3_colab.py notebooks/MS4_Ext2b_LowConfidence.ipynb --output results/ms4-lowconf`

Section 2 needs the ft-prefix epoch-1 adapter from the Extension 1 run on Google Drive
(`MyDrive/contextcomplete-ms4/runs/ft-prefix/epoch-1`). Sections 1 and 3 do not need it.
Every step skips work already done, so after a disconnect just re-run all cells.
''')
code(f'''
from pathlib import Path
import base64, io, json, os, shutil, subprocess, sys, zipfile
os.environ.update(USE_TF='0', USE_FLAX='0', TOKENIZERS_PARALLELISM='false', HF_ENDPOINT='https://huggingface.co')
print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout)
ROOT = Path('/content/contextcomplete-ms4-lowconf')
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

RESULTS, WORK = Path('results/ms4-lowconf'), Path('runs/ms4-lowconf')
DRIVE = Path('/content/drive/MyDrive/contextcomplete-ms4')
try:  # keep long-running outputs on Drive so a disconnect loses nothing
    from google.colab import drive
    drive.mount('/content/drive')
    for local in (RESULTS, WORK):
        target = DRIVE / local
        target.mkdir(parents=True, exist_ok=True)
        if not local.is_symlink():
            shutil.rmtree(local, ignore_errors=True)
            local.parent.mkdir(parents=True, exist_ok=True)
            local.symlink_to(target)
    print('Saving to Google Drive:', DRIVE)
except Exception as error:
    print('Drive not mounted; files live only on this Colab machine:', error)
    RESULTS.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)
''')
code('''
python('-m', 'pip', 'install', '-q', 'transformers==4.57.3', 'accelerate==1.11.0', 'peft==0.17.1',
       'bitsandbytes==0.48.2', 'rouge-score==0.1.2', 'bert-score==0.3.13', 'scikit-learn')
from huggingface_hub import snapshot_download
from common import digest
CONFIG = json.loads(Path('ms3-config.json').read_text())
GEN, EVAL = CONFIG['generator'], CONFIG['evaluation']
QWEN, SCORER = '.models/qwen', '.models/bertscore'
for repo, revision, folder, patterns in [
        (GEN['model'], GEN['revision'], QWEN, ['*.json', '*.safetensors', 'merges.txt']),
        (EVAL['bert_model'], EVAL['bert_revision'], SCORER, ['*.json', '*.safetensors', 'vocab.txt'])]:
    snapshot_download(repo, revision=revision, local_dir=folder, allow_patterns=patterns, token=False)
    Path(folder, 'download_manifest.json').write_text(json.dumps({'repo': repo, 'revision': revision}))

def score(split, predictions, label):
    out = RESULTS / f'{split}-{label}-scores.jsonl'
    if not out.exists():
        python('score.py', '--gold', f'data/processed/{split}.jsonl', '--predictions', predictions,
               '--output', RESULTS / f'{split}-{label}-metrics.json', '--per-example', out,
               '--bert-model', SCORER, '--bert-layers', EVAL['bert_layers'], '--device', 'cuda')
    return out

# BM25 prompts; dev/test must be byte-identical to those behind the saved primary and 7B runs
PROMPTS = {}
for split in ('train', 'dev', 'test'):
    PROMPTS[split] = WORK / f'{split}-bm25-inputs.jsonl'
    if not PROMPTS[split].exists():
        python('ms3-retrieve.py', '--inputs', f'data/processed/{split}.jsonl', '--output', PROMPTS[split],
               '--method', 'bm25', '--top-k', 1, '--context-tokens', CONFIG['context_tokens'],
               '--max-input-tokens', GEN['max_input_tokens'], '--k1', CONFIG['bm25']['k1'], '--b', CONFIG['bm25']['b'])
EXPECTED = {'dev': 'b2b30d259c317cbdcaa5297b68c3a384f98d8aaa92c86b60258e66661c12f66e',
            'test': '38e2aadfbd94529ae218e3d916e8f8a06b4711dbb96fcfcb330261f8beaced42'}
for split, sha in EXPECTED.items():
    assert digest(PROMPTS[split]) == sha, f'{split} prompts differ from the saved runs; stop and report'
print('dev/test prompts identical to the saved primary and 7B runs')

PRIMARY = {s: Path(f'results/ms4/{s}-ft-prefix-epoch-1-bm25-predictions.jsonl') for s in ('dev', 'test')}
PRIMARY_SCORES = {s: Path(f'results/ms4/{s}-ft-prefix-epoch-1-bm25-scores.jsonl') for s in ('dev', 'test')}
LOWCONF = Path('lowconf-inputs.json')

def evaluate():
    config = {s: {'primary_predictions': str(PRIMARY[s]), 'primary_scores': str(PRIMARY_SCORES[s]),
                  'fallback_scores': str(FALLBACK_SCORES[s]),
                  'mbr_predictions': str(RESULTS / f'{s}-mbr-predictions.jsonl'),
                  'mbr_scores': str(RESULTS / f'{s}-mbr-scores.jsonl')} for s in ('dev', 'test')}
    config['cascade_fraction'] = 0.2
    config['ext2_per_example'] = 'results/ms4-confidence/per-example.json'
    config['probe'] = {s: {'features': str(WORK / f'{s}-probe.npz'), 'scores': str(FROZEN_SCORES[s])}
                       for s in ('train', 'dev', 'test')}
    LOWCONF.write_text(json.dumps(config, indent=1))
    python('ms4-lowconf-eval.py', 'eval', '--config', LOWCONF, '--output', RESULTS / 'summary.json')

FROZEN = {'train': Path('results/ms4-confidence/train-bm25-predictions.jsonl'),
          'dev': Path('results/ms3-utility/dev-bm25-predictions.jsonl'),
          'test': Path('results/ms3/test-bm25-default-predictions.jsonl')}
FROZEN_SCORES = {'train': Path('results/ms4-confidence/train-bm25-scores.jsonl'),
                 'dev': Path('results/ms3-utility/dev-bm25-scores.jsonl'),
                 'test': Path('results/ms3/test-bm25-default-scores.jsonl')}
''')
markdown('''
## 1. Cascade: Qwen2.5-7B (NF4) + BM25 on test

Same script and settings as the MS3 dev 7B run (`generate-7b.py`, greedy, NF4, seed 5300).
The evaluation below prints the pre-registered rule **A** for dev (already known) and test (new).
''')
code('''
TEST_7B = RESULTS / 'test-7b-bm25-predictions.jsonl'
python('generate-7b.py', '--inputs', PROMPTS['test'], '--output', TEST_7B, '--model', 'Qwen/Qwen2.5-7B',
       '--revision', 'd149729398750b98c0af14eb82c78cfe92750796', '--device', 'cuda', '--resume',
       '--seed', GEN['seed'], '--max-input-tokens', GEN['max_input_tokens'], '--max-new-tokens', GEN['max_new_tokens'])
FALLBACK_SCORES = {'dev': Path('results/ms3-generator-7b/dev-7b-bm25-scores.jsonl'),
                   'test': score('test', TEST_7B, '7b-bm25')}
import torch, gc; gc.collect(); torch.cuda.empty_cache()
evaluate()
''')
markdown('''
## 2. Sampling: consistency confidence and MBR

Needs the ft-prefix epoch-1 adapter. Its hash must match the adapter that produced the saved primary outputs.
''')
code('''
import glob
ADAPTER_SHA = '411c66dd2f1c5bc8c587cfe0e34aff4abd89424015acbf9f2d3adeb34fe7c696'
# Extension 1 linked runs/ms4 -> MyDrive/contextcomplete-ms4/runs; search Drive by hash to be safe
candidates = [DRIVE / 'runs/ft-prefix/epoch-1', DRIVE / 'runs/ms4/ft-prefix/epoch-1']
candidates += [Path(h).parent for h in glob.glob('/content/drive/MyDrive/**/adapter_model.safetensors', recursive=True)]
ADAPTER = next((c for c in candidates if (c / 'adapter_model.safetensors').exists()
                and digest(c / 'adapter_model.safetensors') == ADAPTER_SHA), None)
if ADAPTER is None:
    for c in candidates:
        if (c / 'adapter_model.safetensors').exists():
            print('found, but different hash:', c)
    raise FileNotFoundError('The ft-prefix epoch-1 adapter (matching hash) is not on Drive. '
                            'Section 3 can run without it.')
print('Using adapter:', ADAPTER)
for split in ('dev', 'test'):
    samples = WORK / f'{split}-samples.jsonl'
    python('ms4-sample.py', '--inputs', PROMPTS[split], '--output', samples, '--model', QWEN, '--adapter', ADAPTER,
           '--n', 8, '--temperature', 0.7, '--top-p', 0.95, '--seed', GEN['seed'],
           '--max-input-tokens', GEN['max_input_tokens'], '--max-new-tokens', GEN['max_new_tokens'])
    shutil.copy(samples, RESULTS / samples.name)
    mbr = RESULTS / f'{split}-mbr-predictions.jsonl'
    python('ms4-lowconf-eval.py', 'mbr', '--samples', samples, '--primary', PRIMARY[split], '--output', mbr)
    score(split, mbr, 'mbr')
evaluate()
''')
markdown('## 3. Hidden-state probe (frozen BM25 system, same data as Extension 2)')
code('''
for split in ('train', 'dev', 'test'):
    out = WORK / f'{split}-probe.npz'
    if not out.exists():
        python('ms4-probe-features.py', '--prompts', PROMPTS[split], '--predictions', FROZEN[split],
               '--model', QWEN, '--output', out)
evaluate()
''')
markdown('## 4. Export results, then save the notebook with outputs')
code('''
import hashlib, textwrap
from IPython.display import display
shutil.copy(LOWCONF, RESULTS / LOWCONF.name)
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
    for path in sorted(RESULTS.iterdir()):
        if path.suffix in ('.json', '.jsonl'):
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
out = ROOT / 'notebooks' / 'MS4_Ext2b_LowConfidence.ipynb'
out.write_text(json.dumps(notebook, indent=1))
print(out, f'{out.stat().st_size / 1e6:.1f} MB')
