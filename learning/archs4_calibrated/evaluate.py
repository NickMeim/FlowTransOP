import os,sys,io,hashlib,json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np,pandas as pd,torch
from scipy.stats import pearsonr,spearmanr
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
import evaluate_translation as et
import moments as tm
ROOT=Path(os.environ['ARCHS4_ROOT'])
et.PREPROC_DIR=ROOT/'preprocessed'
R=Path('runs')
R.mkdir(exist_ok=True)
S=['human','mouse']
dev='cuda'
def bundle():return hashlib.sha256(b"".join(p.read_bytes() for p in sorted(Path(".").glob("*.py"))) + (ROOT/"models"/"calibrated.zip").read_bytes()).hexdigest()
def check(ok):
    if not ok: raise ValueError('Fold validation failed')
def sample_indices(n, max_n, rng):
    if max_n is None or max_n <= 0 or n <= max_n:
        return np.arange(n, dtype=np.int64)
    return np.sort(rng.choice(n, size=int(max_n), replace=False))


def safe_corr(a, b, method="pearson"):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    if method == "spearman":
        return float(spearmanr(a, b).correlation)
    return float(pearsonr(a, b)[0])


def safe_cosine(a, b):
    den = np.linalg.norm(a) * np.linalg.norm(b)
    if den < 1e-12:
        return np.nan
    return float(np.dot(a, b) / den)


def gather_rows(X_lazy, rows, cols=None, bs=512):
    cols = None if cols is None else np.asarray(cols, dtype=np.int64)
    n_features = X_lazy.shape[1] if cols is None else len(cols)
    out = np.empty((len(rows), n_features), dtype=np.float32)
    for start in range(0, len(rows), bs):
        stop = min(start + bs, len(rows))
        block = X_lazy[rows[start:stop], :].numpy()
        if cols is not None:
            block = block[:, cols]
        out[start:stop] = block
    return out


@torch.no_grad()
def translate_rows(X_lazy, rows, enc, flow, dec, device, out_dim, cols=None, bs=256):
    enc.eval()
    flow.eval()
    dec.eval()
    cols = None if cols is None else np.asarray(cols, dtype=np.int64)
    n_features = out_dim if cols is None else len(cols)
    out = np.empty((len(rows), n_features), dtype=np.float32)
    for start in range(0, len(rows), bs):
        stop = min(start + bs, len(rows))
        X = X_lazy[rows[start:stop], :].to(device)
        z = enc(X)
        z_t = et.flow_step_n(flow, z)
        mu, _ = dec(z_t)
        block = mu.cpu().numpy()
        if cols is not None:
            block = block[:, cols]
        out[start:stop] = block
    return out


@torch.no_grad()
def latent_rows(X_lazy, rows, enc, device, flow=None, bs=512):
    enc.eval()
    if flow is not None:
        flow.eval()
    blocks = []
    for start in range(0, len(rows), bs):
        stop = min(start + bs, len(rows))
        X = X_lazy[rows[start:stop], :].to(device)
        z = enc(X)
        if flow is not None:
            z = et.flow_step_n(flow, z)
        blocks.append(z.cpu().numpy())
    return np.vstack(blocks).astype(np.float32)


def centroid_row(pred, target, fold, direction, model_type, space, feature_set, comparison):
    pred_cent = pred.mean(axis=0)
    target_cent = target.mean(axis=0)
    return {
        "fold": fold,
        "direction": direction,
        "model_type": model_type,
        "space": space,
        "feature_set": feature_set,
        "comparison": comparison,
        "n_source": pred.shape[0],
        "n_target": target.shape[0],
        "n_features": pred.shape[1],
        "centroid_euclidean": float(np.linalg.norm(pred_cent - target_cent)),
        "centroid_cosine": safe_cosine(pred_cent, target_cent),
        "centroid_pearson": safe_corr(pred_cent, target_cent, "pearson"),
        "centroid_spearman": safe_corr(pred_cent, target_cent, "spearman"),
    }


def nearest_target_summary(pred, target, k=10, chunk_size=128):
    kk = min(int(k), target.shape[0])
    if kk < 1:
        return {"mean_top1_cosine": np.nan, "mean_topk_cosine": np.nan}
    pred_norm = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-12)
    target_norm = target / np.maximum(np.linalg.norm(target, axis=1, keepdims=True), 1e-12)
    top1, topk = [], []
    for start in range(0, pred_norm.shape[0], chunk_size):
        stop = min(start + chunk_size, pred_norm.shape[0])
        sim = pred_norm[start:stop] @ target_norm.T
        top_idx = np.argpartition(-sim, kth=kk - 1, axis=1)[:, :kk]
        top_sim = np.take_along_axis(sim, top_idx, axis=1)
        top1.extend(top_sim.max(axis=1).tolist())
        topk.extend(top_sim.mean(axis=1).tolist())
    return {
        "nearest_k": kk,
        "mean_top1_cosine": float(np.mean(top1)),
        "mean_topk_cosine": float(np.mean(topk)),
    }



def summarize_studies(f,co,configs,archive):
    membership=pd.read_csv('moment_membership.csv',dtype={'unit':str})
    stats={};counts={};export={}
    for i,s in enumerate(S):
        members=membership[(membership.species==s)&(membership.role_in_readout=='test')].reset_index(drop=True)
        check(len(members)==len(co[s]['test']) and members.gsm.is_unique)
        sizes=[]
        for g,part in members.groupby('linked_group'):
            x=co[s]['test'][part.index.to_numpy()]
            sizes.append(len(x))
            def add(name,val):
                check(np.isfinite(val).all())
                stats.setdefault((s,name),[]).append(val)
                export[s+'_'+g+'_'+name]=val
            mu,var=tm.mean_and_variance(x.astype(float))
            add('observed_mean',mu);add('observed_variance',var)
            for v,legs in configs.items():
                p=tm.predict_moments(x,legs[i],dev)
                for path,components in p.items():
                    if v=='historical' and path=='direct':continue
                    for k,val in components.items():
                        if k!='total':add(('' if path=='direct' else v+'_')+path+'_'+k,val)
        counts[s]=np.array(sizes)
        for k in ('fixed_reference_mean','fixed_reference_total'):export[s+'_'+k]=co[s][k]
    buf=io.BytesIO()
    np.savez_compressed(buf,**export)
    archive.writestr('study_moments.npz',buf.getvalue())
    rows=[]
    for rule in ('specimen','study'):
        def aggregate(s,prefix,varname):
            means=np.stack(stats[s,prefix+'mean'])
            variances=np.stack(stats[s,prefix+varname])
            weights=counts[s] if rule=='specimen' else None
            mu,between=tm.mean_and_variance(means,weights)
            return mu,between+np.average(variances,axis=0,weights=weights)
        for i,s in enumerate(S):
            obs,var=aggregate(s,'observed_','variance')
            for v in configs:
                arrays=dict(observed_mean=obs,observed_variance=var)
                for key in ('fixed_reference_mean','fixed_reference_total'):arrays[key]=co[s][key]
                for mode in ('direct','cycle','translation'):
                    src=S[1-i] if mode=='translation' else s
                    prefix=('' if mode=='direct' else v+'_')+mode+'_'
                    mean,between=aggregate(src,prefix,'between')
                    cond=np.average(stats[src,prefix+'conditional'],axis=0,weights=counts[src] if rule=='specimen' else None)
                    for key,val in dict(mean=mean,between=between,conditional=cond,total=between+cond).items():
                        arrays[mode+'_'+key]=val
                rows.extend(dict(r,model=v,weighting=rule) for r in tm.score(arrays,s,f))
    df=pd.DataFrame(rows)
    check(len(df)==112 and np.isfinite(df[['pearson','r2','rmse']]).all().all())
    old=pd.read_csv('historical.csv').query('fold==@f')
    cols=['fold','target','path','moment','n_genes']
    audit=df.query("model=='historical'").merge(old,on=cols,suffixes=('','_archive'),validate='many_to_one')
    check(len(audit)==56)
    audit['delta']=(audit.pearson-audit.pearson_archive).abs()
    audit['match']=audit.delta<=5e-5
    archive.writestr('audit.csv',audit.to_csv(index=False))
    archive.writestr('candidates.csv',df.to_csv(index=False))
    passed=[]
    for rule,g in audit.groupby('weighting'):
        print(f,rule,'matched',int(g.match.sum()),'/28, max error',g.delta.max(),flush=True)
        if g.match.all():passed.append(rule)
    if len(passed)==1:
        archive.writestr('moments.csv',df[(df.model=='calibrated')&(df.weighting==passed[0])].to_csv(index=False))
        print('PASS 5AB',f,passed[0],flush=True)
    else:print('REVIEW 5AB',f,'No unique match. Diagnostics retained.',flush=True)

@torch.inference_mode()
def run(f):
    dst=R/f'fold_{f}.zip'
    if dst.exists():return
    co=tm.load_cohorts(ROOT)
    refs=json.loads(Path('references.json').read_text())
    for s in S:
        idx=np.load(et.PREPROC_DIR/f'{s}_fold{f}_train_idx.npy')
        check(hashlib.sha256(idx.tobytes()).hexdigest()==refs[str(2*f)]['diag'][s+'_training_rows_sha256'])
    ck=torch.load(ROOT/'models'/f'fold_{f}_normal.pt',map_location='cpu',weights_only=False)
    args=ck['args'];check(args['fold']==f)
    eh,em,dh,dm,_=et.build_models(args,len(co['human']['genes']),len(co['mouse']['genes']),'cpu')
    for model,key in zip((eh,em,dh,dm),('encoder_human','encoder_mouse','decoder_human','decoder_mouse')):
        model.load_state_dict(ck[key]);model.eval().to(dev)
    rv=torch.load(ROOT/'models'/f'fold_{f}_normal_m2h.pt',map_location='cpu',weights_only=False)
    check(rv['args']==args)
    old=[]
    for weights in [ck['flow_h2m'],rv['flow_m2h']]:
        leg=et.Flow(args['latent_dim'],args['latent_dim']//2,dtype=torch.float)
        leg.load_state_dict(weights)
        old.append(leg.eval().to(dev))
    del ck,rv,weights
    flows=[]
    with ZipFile(ROOT/'models'/'calibrated.zip') as archive:
        for i in range(2):
            flow=et.Flow(args['latent_dim'],args['latent_dim']//2,dtype=torch.float)
            flow.load_state_dict(torch.load(io.BytesIO(archive.read(f'{2*f+i}.pt')),map_location='cpu',weights_only=True))
            flows.append(flow.eval().to(dev))
    fw,bw=flows
    legs=[(eh,dh,fw,bw,dm),(em,dm,bw,fw,dh)]
    history=[(eh,dh,old[0],old[1],dm),(em,dm,old[1],old[0],dh)]
    cols=et.build_orthologue_map(*(co[s]['genes'] for s in S));check(len(cols[0])==15666)
    rows=[]
    for cohort in ['validation','liver']:
        mats=[et.load_val(s,f) if cohort=='validation' else et.LazyMatrix(et.PREPROC_DIR/f'{s}_test_X.npy') for s in S]
        seed=20260511+f
        rng=np.random.default_rng(seed)
        idx=[sample_indices(len(a),10000,rng) for a in mats]
        rng=np.random.default_rng(20260511+101*(f+1))
        ci=[sample_indices(len(a),10000,rng) for a in mats]
        for i,direction in enumerate(['h2m','m2h']):
            j=1-i
            enc,_,flow,_,dec=legs[i]
            def latent(l,indices,trans=False):return latent_rows(mats[l],indices,legs[l][0],dev,flow if trans else None,bs=256)
            if cohort=='validation':
                rr=np.random.default_rng(0)
                a,b=[rr.choice(len(mats[k]),5000,replace=False) for k in (i,j)]
                value=et.mmd_rbf(latent(i,a,True),latent(j,b))
                rows.append(dict(fold=f,cohort=cohort,direction=direction,feature_set='latent',mmd=value))
            else:
                r=centroid_row(latent(i,idx[i],True),latent(j,idx[j]),f,direction,'FlowTransOP','latent','latent','translated_source_vs_real_target')
                rows.append(dict(r,cohort=cohort))
            for stage,inds in [('mmd',idx)]+([('neighbors',ci)] if cohort=='liver' else []):
                t=gather_rows(mats[j],inds[j],bs=256)
                y=translate_rows(mats[i],inds[i],enc,flow,dec,dev,t.shape[1],bs=256)
                for key in ['orthologues','all_target_genes']:
                    x0,t0=(y[:,cols[j]],t[:,cols[j]]) if key=='orthologues' else (y,t)
                    if stage=='mmd':
                        r=dict(fold=f,direction=direction,feature_set=key,mmd=et.mmd_rbf(x0,t0,max_n=10000,seed=seed))
                    else:
                        r=centroid_row(x0,t0,f,direction,'FlowTransOP','expression',key,'translated_liver_source_vs_liver_target')
                        r.update(nearest_target_summary(x0,t0,k=10))
                    rows.append(dict(r,cohort=cohort))
            print('PASS',f,cohort,direction,flush=True)
    tmp=dst.with_suffix('.tmp')
    with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
        summarize_studies(f,co,{'historical':history,'calibrated':legs},z)
        z.writestr('distributions.csv',pd.DataFrame(rows).to_csv(index=False))
        z.writestr('bundle',bundle())
    tmp.replace(dst)
def collect():
    tmp=R/'result.tmp'
    rules=[]
    with ZipFile(tmp,'w',ZIP_DEFLATED,compresslevel=2) as out:
        for name in ['SHA256SUMS','moment_membership.csv','historical.csv']:out.write(name)
        for f in range(10):
            with ZipFile(R/f'fold_{f}.zip') as z:
                check(z.read('bundle').decode()==bundle())
                a=pd.read_csv(z.open('distributions.csv'))
                check(len(a)==16 and a.fold.eq(f).all())
                check(np.isfinite(a.mmd).sum()==10 and np.isfinite(a.centroid_euclidean).sum()==6 and np.isfinite(a.mean_topk_cosine).sum()==4)
                audit=pd.read_csv(z.open('audit.csv'))
                check(len(audit)==56 and audit.fold.eq(f).all())
                passed=[key for key,g in audit.groupby('weighting') if len(g)==28 and g.delta.max()<=5e-5]
                rules.append(passed[0] if len(passed)==1 else 'review')
                for k in ['distributions.csv','audit.csv','study_moments.npz','candidates.csv']:
                    out.writestr(f'fold_{f}/'+k,z.read(k))
        ok=len(set(rules))==1 and rules[0]!='review'
        if ok:
            for f in range(10):
                with ZipFile(R/f'fold_{f}.zip') as z:
                    scores=pd.read_csv(z.open('moments.csv'))
                    check(len(scores)==28 and scores.weighting.eq(rules[0]).all() and scores.model.eq('calibrated').all())
                    out.writestr(f'fold_{f}/moments.csv',z.read('moments.csv'))
        out.writestr('status.json',json.dumps(dict(verified=ok,rules=rules)))
    with ZipFile(tmp) as z:check(z.testzip() is None)
    tmp.replace(R/'A4_figures_v2_results.zip')
    print('PASS S8/S9. Figure 5A-B:', 'PASS' if ok else 'REVIEW REQUIRED',rules)
if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(int(sys.argv[1]))
