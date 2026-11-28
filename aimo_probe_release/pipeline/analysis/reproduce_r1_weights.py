"""Refit the 7 shipped pass-rate probes from the round-1 pass rates and the cached prompt activations at the
shipped layer/pooling; compare mu/sd/w/b with the probe files inside a bundle ZIP.
Paths (env vars): PASSRATES (round-1 analysis/out/passrates.parquet), PROBES_ZIP (any submitted bundle ZIP),
FEATURES (dir with <cfg>.npz: ids, X, last_layers, mean_layers), OUT_JSON (result)."""
import io,zipfile,json,os
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
R=Path(__file__).resolve().parent
PASSRATES=Path(os.environ.get('PASSRATES',R/'out'/'passrates.parquet'));PROBES_ZIP=Path(os.environ.get('PROBES_ZIP',R.parents[1]/'bundles'/'main_076_fast.zip'))
FEATURES=Path(os.environ.get('FEATURES',R/'features_r1'));OUT_JSON=Path(os.environ.get('OUT_JSON',R/'out'/'r1_weight_reproduction.json'))
pr=pd.read_parquet(PASSRATES);results=[]
with zipfile.ZipFile(PROBES_ZIP) as z:
 for name in z.namelist():
  if not name.endswith('.npz'):continue
  a=np.load(io.BytesIO(z.read(name)),allow_pickle=False);parts=Path(name).stem.split('__');cfg=parts[1]+('-'+parts[2] if len(parts)>2 else '');f=np.load(FEATURES/(cfg+'.npz'),allow_pickle=False);dim=len(a['w']);kind=str(a['kind']);layers=f[kind+'_layers'].tolist();start=(0 if kind=='last' else len(f['last_layers'])*dim)+layers.index(int(a['layer']))*dim;X=f['X'][:,start:start+dim];pos=pd.Series(np.arange(len(f['ids'])),index=f['ids']);d=pr[(pr.model==cfg)&pr.set.isin(['pool300','pool_extra'])].drop_duplicates('id');x=X[pos.loc[d.id].to_numpy()];y=np.log((d.k+.5)/(d.n-d.k+.5)).to_numpy();sc=StandardScaler().fit(x);m=RidgeCV(alphas=np.logspace(0,5,11)).fit(sc.transform(x),y);result={'cfg':cfg,'n':len(d),'alpha':float(m.alpha_),'mu_max_difference':float(np.max(np.abs(sc.mean_-a['mu']))),'sd_max_difference':float(np.max(np.abs(sc.scale_-a['sd']))),'weight_max_difference':float(np.max(np.abs(m.coef_-a['w']))),'bias_difference':float(abs(m.intercept_-a['b']))};results.append(result);print(result,flush=True)
OUT_JSON.write_text(json.dumps(results,indent=2)+'\n')
