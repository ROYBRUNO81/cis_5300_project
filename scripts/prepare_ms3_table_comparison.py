import json,re,requests,runpy,zipfile,io,base64,ast
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from bs4 import BeautifulSoup
from tokenizers import Tokenizer
matched = '--matched' in sys.argv
out=Path('results/ms3-matched-tables' if matched else 'results/ms3-tables')
out.mkdir(exist_ok=True)
meta={r['paper_id']:r for r in map(json.loads,open('data/raw/metadata.jsonl'))}
bm=runpy.run_path('ms3-retrieve.py')['bm25']
tok=Tokenizer.from_file('results/ms3-shortlist-audit/qwen-tokenizer.json')
rows=list(map(json.loads,open('data/processed/dev.jsonl')))
pat=r'\b(?:tables?|tab\.)\s*([IVX]+\b|\d+)'
def norm(v):return re.sub('[^a-z0-9]','',v.lower())
def process(r):
 ref=re.search(pat,r['prefix'],re.I)[1];num={'V':'5'}.get(ref,ref)
 url=meta[r['paper_id']]['abs_url'].replace('http:','https:').replace('/abs/','/html/')
 rec=dict(example_id=r['example_id'],url=url,reference=ref)
 resp=requests.get(url,timeout=25)
 if resp.status_code!=200:return rec|{'status':'HTML unavailable'},None
 s=BeautifulSoup(resp.content,'html.parser')
 for m in s.select('math'):m.replace_with(m.get('alttext',''))
 q=norm(r['prefix'])[-100:]
 matches=[(SequenceMatcher(None,q,norm(p.get_text(' ',strip=True)),autojunk=False).find_longest_match().size,i,p) for i,p in enumerate(s.select('p.ltx_p'))]
 n,_,p=max(matches,key=lambda v:v[0]);tab=s.select_one('figure[id$=".T'+num+'"]')
 rec['matched_chars']=n
 if n<min(45,len(q)) or not tab:return rec|{'status':'unresolved alignment'},None
 if not any(f is tab for f in p.find_all_previous('figure')):return rec|{'status':'table follows prefix'},None
 caption=tab.find('figcaption'); heading=caption.get_text(' ',strip=True) if caption else 'Table '+ref
 lines=[];headers=[];carry={}
 for tr in tab.select('tr'):
  cells=tr.find_all(['th','td'],recursive=False)
  if not cells:continue
  values={col:value for col,(left,value) in carry.items()}
  carry={col:(left-1,value) for col,(left,value) in carry.items() if left>1}
  col=0
  for cell in cells:
   while col in values:col+=1
   value=cell.get_text(' ',strip=True) or '—'
   width=int(cell.get('colspan',1));height=int(cell.get('rowspan',1))
   for pos in range(col,col+width):
    values[pos]=value if pos==col else ''
    if height>1:carry[pos]=(height-1,values[pos])
   col+=width
  line=' | '.join(values[pos] for pos in sorted(values))
  (headers if tr.find_parent('thead') or all(c.name=='th' for c in cells) else lines).append(line)
 if not headers and lines:headers=[lines.pop(0)]
 head=heading+'\n'+'\n'.join(headers)
 scores=bm(r['prefix'],lines,1.2,.75) if lines else []
 selected=[]
 for i in sorted(range(len(lines)),key=lambda i:-scores[i]):
  test=sorted(selected+[i]);text=head+'\n'+'\n'.join(lines[j] for j in test)
  if len(tok.encode(text,add_special_tokens=False).ids)<=256:selected=test
 if not selected and not matched:return rec|{'status':'header/rows exceed budget'},None
 context=head+'\n'+'\n'.join(lines[i] for i in selected)
 if matched:
  from ms3_matched_rows import select
  # Section headings can be stored inside thead as well as tbody.
  ordered=[tr for tr in tab.select('tr')]
  if any('Base Model:' in h for h in headers):
   lines=[]
   for tr in ordered:
    cells=[c.get_text(' ',strip=True) for c in tr.find_all(['th','td'],recursive=False)]
    if cells:lines.append(' | '.join(cells))
  context=select(r['prefix'],headers,lines,tok)
  if not context:return rec|{'status':'no measurements fit'},None
 rec.update(status='eligible',context=context,rows_selected=len(selected),rows_available=len(lines))
 item={k:r[k] for k in ['example_id','paper_id','domain','target_words']};item['prefix']=context+'\n\n'+r['prefix']
 return rec,item
with ThreadPoolExecutor(8) as ex:results=list(ex.map(process,[r for r in rows if re.search(pat,r['prefix'],re.I)]))
manifest=[a for a,b in results]; inputs=[b for a,b in results if b]
(out/'eligibility.json').write_text(json.dumps(manifest,indent=2))
def jl(rs):return ''.join(json.dumps(r)+'\n' for r in rs)
(out/'table-inputs.jsonl').write_text(jl(inputs))
ids={r['example_id'] for r in inputs}
pred=[r for r in map(json.loads,open('results/ms3-utility/dev-bm25-predictions.jsonl')) if r['example_id'] in ids]
assert len(pred)==len(inputs)
b=io.BytesIO()
with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
 for f in ['strong-baseline.py','common.py']:z.write(f,f)
 z.writestr('table.jsonl',jl(inputs));z.writestr('comparison.json',json.dumps([{'example_id':r['example_id'],'gold':r['target'],'prefix':r['prefix'],'bm25':next(v['prediction'] for v in pred if v['example_id']==r['example_id']),'table':next(a['context'] for a in manifest if a['example_id']==r['example_id'])} for r in rows if r['example_id'] in ids]))
n=json.load(open('notebooks/archive/MS3_Claim_Evidence_Colab.ipynb'))
n['cells'][1]['source']='import os\nimport subprocess\nimport sys\nfrom pathlib import Path\n\n# use Colab\'s CUDA-enabled torch with private copies of the model libraries\ndeps = Path(\'/content/ms3-table-deps-4.57.3\')\nsubprocess.run([\n    sys.executable, \'-m\', \'pip\', \'install\', \'--quiet\', \'--upgrade\', \'--no-deps\',\n    \'--target\', str(deps), \'transformers==4.57.3\', \'huggingface-hub==0.36.2\',\n    \'tokenizers==0.22.2\', \'safetensors>=0.4.3,<1\',\n], check=True)\nmodel_env = os.environ.copy()\nmodel_env[\'PYTHONPATH\'] = os.pathsep.join(filter(None, [str(deps), model_env.get(\'PYTHONPATH\')]))\nsubprocess.run([sys.executable, \'-c\',\n    "import torch, transformers, huggingface_hub; from transformers import Qwen2ForCausalLM; "\n    "assert transformers.__version__ == \'4.57.3\' and huggingface_hub.__version__ == \'0.36.2\'; "\n    "assert torch.cuda.is_available(), \'Select a GPU runtime\'"],\n    env=model_env, check=True)\n'.splitlines(True)
n['cells'][0]['source']=['# Table references in dev continuations\nRun all cells on a Colab GPU. The comparison reuses saved BM25 predictions. Inspect each pair against the gold condition, comparator, metric, values and direction. Report gains, losses, ties and incorrect numbers.']
code="""import os,zipfile,base64,io,subprocess,sys,json
from pathlib import Path
import sys
root=Path('/content/ms3-table-comparison')
root.mkdir(exist_ok=True)
os.chdir(root)
zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall()
subprocess.run([sys.executable,'strong-baseline.py','--inputs','table.jsonl','--output','table-predictions.jsonl','--revision','8faed761d45a263340a0528343f099c05c9a4323','--device','cuda'],env=model_env,check=True)
pred={r['example_id']:r['prediction'] for r in map(json.loads,open('table-predictions.jsonl'))}
pairs=json.load(open('comparison.json'))
for row in pairs:
    row['table_prediction']=pred[row['example_id']]
    print(json.dumps(row,ensure_ascii=False,indent=2))
Path('paired-results.json').write_text(json.dumps(pairs,indent=2))
""".replace('PAYLOAD',repr(base64.b64encode(b.getvalue()).decode()))
ast.parse(code);n['cells'][2]['source']=code.splitlines(True);n['cells'][3]['source']=['from google.colab import files\n','files.download("paired-results.json")']
for c in n['cells']:
 if c['cell_type']=='code':c.update(outputs=[],execution_count=None)
if matched:
 old=json.loads(Path('notebooks/archive/MS3_Table_Evidence_Colab.ipynb').read_text())
 raw=''.join(''.join(o.get('text',[])) for cell in old['cells'] for o in cell.get('outputs',[]))
 decoder=json.JSONDecoder(); prior={}
 for m in re.finditer(r'\{\s*"example_id"',raw):
  try: obj,_=decoder.raw_decode(raw[m.start():])
  except ValueError: continue
  if 'table_prediction' in obj:prior[obj['example_id']]=obj['table_prediction']
 assert set(prior)==ids
 revision=requests.get('https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B',timeout=20).json()['sha']
 code=code.replace('/content/ms3-table-comparison','/content/ms3-matched-table-comparison')
 code+=f"\nprior={prior!r}\n"
 code+=f"subprocess.run([sys.executable,'strong-baseline.py','--inputs','table.jsonl','--output','small-predictions.jsonl','--model','Qwen/Qwen2.5-0.5B','--revision',{revision!r},'--device','cuda'],env=model_env,check=True)\n"
 code+="small={r['example_id']:r['prediction'] for r in map(json.loads,open('small-predictions.jsonl'))}\nfor row in pairs:\n    row['original_table_prediction']=prior[row['example_id']]\n    row['matched_0_5B']=small[row['example_id']]\nPath('paired-results.json').write_text(json.dumps(pairs,indent=2))\nprint(json.dumps(pairs,indent=2))"
 ast.parse(code)
 n['cells'][2]['source']=code.splitlines(True)
 n['cells'][0]['source']=['# Matched table rows on five development cases\nRun all cells on a Colab GPU. Compare each saved original output with the matched 1.5B and 0.5B outputs. Score condition, comparator, metric, values and direction against gold.']
Path('notebooks/archive/MS3_Matched_Table_Colab.ipynb' if matched else 'notebooks/archive/MS3_Table_Evidence_Colab.ipynb').write_text(json.dumps(n,indent=1))
print([(a['example_id'],a['status'],a.get('rows_selected')) for a in manifest]);print(next(a['context'] for a in manifest if a['example_id']=='2507.05184:4'))
