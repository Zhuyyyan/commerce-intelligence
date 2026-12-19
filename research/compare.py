from pathlib import Path
import sys,json,hashlib,pandas as pd,numpy as np
base=Path(sys.argv[1])
ref=json.loads(Path(__file__).with_name('reference.json').read_text())
rows=[]
for k,v in ref.items():
 p=base/k
 if not p.exists():rows.append([k,'file','expected','missing',None,0,'MISSING']);continue
 if type(v)==str:
  h=hashlib.sha256(p.read_bytes()).hexdigest()
  rows.append([k,'SHA256',v,h,None,0,'PASS' if v==h else 'CHECK']);continue
 d=pd.read_csv(p,float_precision='round_trip')
 if list(d)!=list(v) or len(d)!=len(next(iter(v.values()))):rows.append([k,'schema','reference','changed',None,0,'CHECK']);continue
 for c,a in v.items():
  b=d[c];u=pd.Series(a)
  if b.dtype.kind in 'if' and u.dtype.kind in 'if':
   delta=(b-u).abs(); i=int(delta.fillna(0).argmax());err=float(delta.fillna(0).max())
   tol=0 if b.dtype.kind=='i' or c in ['Threshold','Ratio','K','Original'] else 1e-6 if 'shap' in k else 1e-10
   ok=b.isna().equals(u.isna()) and err<=tol
  else:
   mismatch=b.fillna('').astype(str)!=u.fillna('').astype(str);i=int(mismatch.argmax());ok=not mismatch.any();tol=0;err=int(mismatch.sum())
  rows.append([k,c,str(a[i]),str(b.iloc[i]),err,tol,'PASS' if ok else 'CHECK'])
r=pd.DataFrame(rows,columns=['文件','列或校验','原记录示例','复现对应值','最大绝对差或不符数','容差','状态'])
r.to_csv(base.parent/'comparison.csv',index=False,encoding='utf-8-sig')
print(r['状态'].value_counts())
if not r['状态'].eq('PASS').all():sys.exit(2)
