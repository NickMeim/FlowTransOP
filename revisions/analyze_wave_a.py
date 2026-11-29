"""Audit first-pass Wave A results and aggregate across directions/folds within each cell."""
from pathlib import Path, PurePosixPath
import io,json,zipfile,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from revision_metrics import axis_correlations, correlation
from retain_wave_a import OUT, ROOT

BASE=ROOT/'preprocessing/preprocessed_data/revision_inputs_v1'
jobs=json.loads((BASE/'wave_a_jobs.json').read_text())
order=['existing_random_iter0','disjoint_rank4','disjoint_rank3','disjoint_rank2','disjoint_rank1','overlap_repeat0']
labels=['Random','Rank 4','Rank 3','Rank 2','Rank 1','Overlap']
names={'reference':'FlowTransOP','shuffled_x':'Shuffled X','training_reference_weighted':'TRANSACT weighted','target_training_mean':'Training mean'}
metrics=['pearson_flat','pearson_training_mean_removed','pearson_per_gene_mean','rmse','mse_improvement_over_mean']
scores=[]; times=[]; duplicates=[]; missing=[]; verified=0
def hashed(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()
def save(frame,name):
    frame.to_csv(OUT/name,index=False,float_format='%.12g')
with zipfile.ZipFile(OUT/'retained.zip') as z:
    members=set(z.namelist())
    def readj(path): return json.loads(z.read(path))
    def readcsv(path): return pd.read_csv(io.BytesIO(z.read(path)))
    def npz(path): return np.load(io.BytesIO(z.read(path)),allow_pickle=False)
    def same(a,b): np.testing.assert_array_equal(a,b)
    archived=[s for s in members if s.endswith('/revision_inputs_v1/manifest.json')]
    assert archived and all(hashlib.sha256(z.read(s)).hexdigest()==hashed(BASE/'manifest.json') for s in archived)
    expected=hashed(BASE/'manifest.json')
    manifest=json.loads((BASE/'manifest.json').read_text())
    splits={s['id']:s for s in manifest['splits']}
    feats={f['id']:f for f in manifest['feature_sets']}
    for idx,j in enumerate(jobs):
        task=j['task_id']; matches=[s for s in members if s.endswith(f'/training/{task}/completed.json')]
        if not matches: missing.append(dict(index=idx,**j));continue
        assert len(matches)==1,task
        base=matches[0].rsplit('/',1)[0];mark=readj(matches[0]); assert mark['mode']=='training' and mark['task_id']==task
        source=base+'/flow'; cfg=readj(base+'/launch_config.json')
        assert cfg['task']==j and cfg['manifest_sha256']==expected
        args=readj(source+'/run_plan.json')['arguments']
        assert (args['ae_epochs'],args['flow_epochs'],args['conditional_flow_lambda'])==(1000,1000,.01)
        split=splits[f"{j['cell']}_fold{j['fold']}"]; ft=feats[task]
        assert not set(split['train_ids']) & set(split['validation_ids'])
        flow=readcsv(source+'/baseline_metrics.csv')
        flow=flow[(flow.split=='test') & (flow.evaluation_protocol=='original_inputs_and_targets')].copy()
        trials=[('reference',0),('shuffled_x',0)]+[('transact_only',i) for i in range(j['permutations'])]
        keys={(k,i,d) for k,i in trials for d in ('1to2','2to1')}
        assert len(flow)==len(keys) and set(flow[['baseline','repeat','direction']].itertuples(index=False,name=None))==keys,task
        attempts=PurePosixPath(mark['baseline_outputs']).name
        basecpu=f'{base}/baselines/{attempts}'; cpu=readcsv(basecpu+'/metrics.csv').rename(columns={'predictor':'baseline'})
        assert len(cpu)==4 and cpu.task_id.eq(task).all() and set(zip(cpu.baseline,cpu.direction))=={(m,d) for m in ['target_training_mean','training_reference_weighted'] for d in ['1to2','2to1']}
        cpu['repeat']=0
        info=readj(base+'/runtime_environment.json')
        for line in z.read(base+'/component_timing.jsonl').splitlines():
            r=json.loads(line);times.append(dict(r,cell=j['cell'],partition=j['partition'],gpu=info['gpu'],n_train=j['n_train']))
        for d,gn in [('1to2','genes_2'),('2to1','genes_1')]:
            rows=flow[flow.direction==d].set_index(['baseline','repeat'])
            target=None
            for (method,rep),row in rows.iterrows():
                with npz(f'{source}/tasks/{task}/{method}/repeat_{rep:02d}/{d}_test_original_inputs_and_targets_expression.npz') as f:
                    same(f['genes'],ft[gn]);same(f['sample_ids'],split['validation_ids'])
                    y=f['observed'].astype(float);p=f['predicted'].astype(float);mu=f['training_target_mean']
                    if target is None:target=y;center=mu
                    else:same(target,y);same(mu,center)
                    np.testing.assert_allclose([correlation(p,y),correlation(p-mu,y-mu),np.nanmean(axis_correlations(p,y,0))],row[metrics[:3]].to_numpy(float),atol=1e-9)
                    verified+=1
                if method=='transact_only':
                    ref=rows.loc[('reference',0)]
                    for col in ['flow_seed','autoencoder_seed_domain1','autoencoder_seed_domain2']: assert row[col]==ref[col]
            with npz(f'{basecpu}/{task}/{d}_weights.npz') as w:
                same(w['reference_ids'],split['train_ids']);same(w['query_ids'],split['validation_ids'])
                weights=w['normalized_weights']; np.testing.assert_allclose(weights.sum(1),1,atol=1e-6)
            with npz(f'{basecpu}/{task}/{d}_training_reference_weighted_predictions.npz') as f:
                same(f['genes'],ft[gn]);same(f['sample_ids'],split['validation_ids'])
                y=f['observed'];p=f['predicted'];mu=f['training_target_mean']
                np.testing.assert_allclose(y,target,atol=1e-6,rtol=1e-6)
                np.testing.assert_allclose(center,mu,atol=1e-6,rtol=1e-6)
                wrow=cpu[(cpu.direction==d)&(cpu.baseline=='training_reference_weighted')].iloc[0]
                np.testing.assert_allclose([correlation(p,y),correlation(p-mu,y-mu)],wrow[metrics[:2]].to_numpy(float),atol=1e-9)
        if j['permutations']:
            perm=[]
            for rep in range(j['permutations']):
                with npz(f'{source}/tasks/{task}/transact_only/repeat_{rep:02d}/permutations.npz') as f:
                    same(f['domain1'],np.arange(489));perm.append(f['domain2'].tobytes())
            assert len(set(perm))==len(perm)
        frame=pd.concat([flow,cpu],ignore_index=True)
        frame['cell']=j['cell'];frame['fold']=j['fold'];frame['partition']=j['partition']
        frame['train_gene_correlation']=ft['training_mean_cross_gene_pearson'];frame['overlap_count']=ft['shared_gene_count']
        scores.append(frame)
    assert z.testzip() is None
pd.DataFrame(missing,columns=['index',*jobs[0]]).to_csv(OUT/'missing.csv',index=False)
all_scores=pd.concat(scores,ignore_index=True); save(all_scores,'heldout.csv')
times=pd.DataFrame(times); save(times,'component_times.csv')
t=times[(times.phase.isin(['train_autoencoder','train_flow']))&(times.stage=='reference')&(times.status=='completed')&(times.starting_checkpoint_epochs==0)]
ae=t[t.phase=='train_autoencoder'].groupby('task_id').seconds.agg(['sum','count']);ae=ae[ae['count']==2]
flows=t[t.phase=='train_flow'].copy().merge(ae[['sum']],left_on='task_id',right_index=True)
flows['minutes_first']=(flows.seconds+flows['sum'])/60;flows['minutes_flow']=flows.seconds/60
flows['configured_batch']=np.where(flows.n_train<950,256,512)
rt=flows[flows.direction=='1to2'].groupby(['gpu','configured_batch']).minutes_first.agg(['count',lambda s:s.quantile(.25),'median',lambda s:s.quantile(.75)])
rt.columns=['n','q25','median','q75'];save(rt.reset_index(),'runtime_first_direction.csv')
primary=all_scores[all_scores.baseline.isin(names)]
cell=primary.groupby(['cell','partition','baseline'])[metrics].mean().reset_index();save(cell,'per_cell.csv')
summary=cell.groupby(['partition','baseline'])[metrics].median().reset_index();save(summary,'bracket_medians.csv')
ref=all_scores[all_scores.baseline=='reference']
per=all_scores[all_scores.baseline=='transact_only'].merge(ref,on=['task_id','direction'],suffixes=('','_ref'),validate='many_to_one')
for col in metrics:per[col+'_delta']=per[col]-per[col+'_ref']
save(per,'paired_orders.csv')
delta=[m+'_delta' for m in metrics]
ordermeans=per.groupby(['cell','partition','direction'])[delta].mean().reset_index()
pcell=ordermeans.groupby('cell')[delta].mean();save(pcell.reset_index(),'permutation_per_cell.csv')
def figsave(fig,name):
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(OUT/f'{name}.{ext}',dpi=170,bbox_inches='tight')
    plt.close(fig)
colors=['#245d83','#a74f19','#048775','#777777']
fig,axs=plt.subplots(2,1,figsize=(9,6.4),sharex=True)
for n,(ax,m,title) in enumerate(zip(axs,metrics,['Raw pooled Pearson r','Pooled Pearson r after training gene-mean subtraction'])):
    for k,(method,c) in enumerate(zip(names,colors)):
        vals=[cell[(cell.partition==part)&(cell.baseline==method)][m].dropna().values for part in order]
        if not any(v.size for v in vals):continue
        x=np.arange(6)+(k-1.5)*.18
        b=ax.boxplot(vals,positions=x,widths=.145,patch_artist=True,manage_ticks=False,showfliers=True,medianprops=dict(color='black'),flierprops=dict(markersize=2))
        for patch in b['boxes']:patch.set_facecolor(c)
        if n==0:ax.plot([],[],lw=7,color=c,label=names[method])
    ax.axhline(0,color='.5',linestyle=':',lw=.8);ax.set_ylabel('Pearson r');ax.set_title(title,loc='left',fontsize=12)
axs[0].legend(fontsize=9,ncol=4,loc='upper center',bbox_to_anchor=(.5,1.37),frameon=False)
axs[-1].set_xticks(range(6),labels);figsave(fig,'accuracy')
fig,ax=plt.subplots(figsize=(8,4))
for k,m in enumerate(metrics[:2]):
    v=[ordermeans[ordermeans.partition==part].groupby('cell')[m+'_delta'].mean().values for part in order]
    b=ax.boxplot(v,positions=np.arange(6)+(k-.5)*.25,widths=.2,patch_artist=True,manage_ticks=False,medianprops=dict(color='black'),flierprops=dict(markersize=3))
    for patch in b['boxes']:patch.set_facecolor(colors[k])
    ax.plot([],[],lw=7,color=colors[k],label=['Raw','Centered'][k])
ax.axhspan(-.02,.02,color='.9',zorder=-1);ax.axhline(0,color='.4',lw=.9);ax.set_xticks(range(6),labels);ax.set_ylabel('Permuted minus reference Pearson r');ax.legend(frameon=False);figsave(fig,'permutation')
print('TASKS',len(scores),'MISSING',len(missing),'VERIFIED FLOW PREDICTIONS',verified)
print(summary.pivot(index='partition',columns='baseline',values=metrics[:2]).round(3).to_string())
print('PERM',pcell[delta[:2]].describe().round(4).to_string())
print('RUNTIME',rt.round(2).to_string())
