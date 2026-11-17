"""Import only the published fallback counts from the stored check summary."""
import argparse,csv,re
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--input',type=Path,default=Path('/home/syed/scratch/karima-v130/from-vm2-strip_prompt_check.txt'))
p.add_argument('--output',type=Path,default=Path('results/review/dea/v132_strip_prompt.csv'))
a=p.parse_args();s=a.input.read_text()
pattern=r'(?m)^(pythia-1\.4b|gpt-neo-1\.3b)\s+true_prefix\s+42\s+(\d+)\s+(\d+)\s+([\d.]+)%\s*$'
rows=re.findall(pattern,s)
assert len(rows)==2 and {r[0] for r in rows}=={'pythia-1.4b','gpt-neo-1.3b'}
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.output.open('w',newline='') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(('model','condition','seed','processed','fallback'))
 for model,n,fallback,share in rows:
  assert abs(100*int(fallback)/int(n)-float(share))<1e-12
  w.writerow((model,'true_prefix',42,int(n),int(fallback)))
