from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import pandas as pd,numpy as np,itertools
base=within=wv=arch=Path(__file__).parent/'data'
out=base.parent/'results'
out.mkdir(exist_ok=True)
def flip(x):
 x=np.asarray(x,float)
 signs=1-2*((np.arange(2**len(x))[:,None]>>np.arange(len(x)))&1)
 return (abs((signs*x).mean(1))>=abs(x.mean())-1e-14).mean()
def boot(x):
 return np.quantile(np.random.default_rng(20261217).choice(np.asarray(x),(100000,len(x))).mean(1),[.025,.975])
p=pd.read_csv(wv/'paired_orders.csv')
k='pearson_training_mean_removed'
assert len(p)==264 and p.cell.nunique()==16 and p.task_id.nunique()==96
assert all(p[c].equals(p[c+'_ref']) for c in ['cell','fold','flow_seed','autoencoder_seed_domain1','autoencoder_seed_domain2','n_samples'])
assert p.groupby('cell').fold.nunique().max()==1
assert not p.duplicated(['task_id','direction','permutation_seed']).any()
p['delta']=p[k]-p[k+'_ref']
assert np.allclose(p.delta,p[k+'_delta'])
bytask=p.groupby(['cell','task_id','direction','subset_label']).delta.mean().reset_index()
x=bytask.groupby('cell').delta.mean()
assert np.allclose(x,pd.read_csv(wv/'permutation_per_cell.csv').set_index('cell').loc[x.index,k+'_delta'])
print('order',x.mean(),boot(x),flip(x),x.min(),x.max(),(x>0).sum(),p.delta.min(),p.delta.max(),abs(p.delta).median())

from scipy.stats import wilcoxon, binomtest
def holm(p):
 p=np.asarray(p); order=np.argsort(p)
 return np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))[np.argsort(order)]
def save(rows,n):
 t=pd.DataFrame(rows)
 if 'p' in t:
  t['adjusted']=t.groupby('family',sort=False).p.transform(holm)
 t.to_csv(out/(n+'.csv'),index=False)
 return t
def read(n):return pd.read_csv(base/(n+'.csv'))
rows=[]
def check(family,contrast,d):
 d=d.sort_index()
 assert len(d)==16 and d.index.nunique()==16 and np.isfinite(d).all()
 lo,hi=boot(d)
 rows.append(dict(family=family,contrast=contrast,mean=d.mean(),lo=lo,hi=hi,p=flip(d),positive=(d>0).sum(),median=d.median(),signed_rank=wilcoxon(d,alternative='two-sided',method='exact').pvalue))
check('overall order','all',x)
for gr,v in bytask.groupby('subset_label'):check('order by panel',gr,v.groupby('cell').delta.mean())
b=read('cell_curves')
ss=read('cell_sample_specificity')
c=read('cell_means').merge(read('cell_error'),on=['cell','bracket','baseline'],validate='one_to_one')
for name,slug in [('Rank 1','disjoint_rank1'),('Random','random')]:
 v=c[c.bracket==name].set_index(['cell','baseline'])
 baseflow=v.xs('reference',level=1); wt=v.xs('training_reference_weighted',level=1)
 for label,metric in [('full',k),('shuffled',k),('mean raw','pearson_flat')]:
  other={'full':wt,'shuffled':v.xs('shuffled_x',level=1),'mean raw':v.xs('target_training_mean',level=1)}[label]
  check('performance',name+' F minus '+label,baseflow[metric]-other[metric])
 for label,dv in [('F',baseflow),('W',wt)]:check('performance',name+' '+label+' relative RMSE minus 1',dv.relative_rmse-1)
 spec=ss[ss.bracket==slug].set_index(['cell','baseline'])
 F=spec.xs('reference',level=1);W=spec.xs('training_reference_weighted',level=1)
 np.testing.assert_allclose(F.centered_r.sort_index(),baseflow[k].sort_index(),atol=1e-7)
 check('identity',name+' F observed minus reassigned',F.raw_pairing_gain)
 key='correct_target_rank_within_dose_time'
 check('identity',name+' F minus chance',F[key]-0.5)
 check('identity',name+' W minus chance',W[key]-0.5)
 check('identity',name+' F minus W',F[key]-W[key])
 if name=='Rank 1':
  w16=b[(b.partition==slug)&(b.capacity=='16')].set_index('cell').centered_median
  check('performance',name+' F minus W16',baseflow[k]-w16)
  check('performance',name+' W16 minus full',w16-wt[k])
check('performance','Rank 1 minus random F',c.query("bracket=='Rank 1' and baseline=='reference'").set_index('cell')[k]-c.query("bracket=='Random' and baseline=='reference'").set_index('cell')[k])
t=save(rows,'L1000')
print(t[['contrast','mean','lo','hi','p','adjusted','signed_rank']].round(6).to_string(index=False))
print('exact sign test',binomtest(sum(x>0),16).pvalue)
t=read('matched_tissues')
t['strain']=t.unit.str.split().str[0]
rows=[]
for organ in ['heart','kidney']:
 dif=t.liver-t[organ]
 u=dif.groupby(t.strain).mean()
 assert len(u)==58 and (t.groupby('strain').size()==20).all()
 checkCI=read('matched_strain_bootstrap').query("organ==@organ and metric=='cosine'").iloc[0]
 np.testing.assert_allclose(u.mean(),checkCI.mean_advantage)
 np.testing.assert_allclose(dif.groupby(t.fold).mean(),read('matched_by_fold').query("organ==@organ and metric=='cosine'").advantage)
 rng=np.random.default_rng(20261217)
 cnt=sum((abs((rng.choice([-1,1],(size,len(u)))*u.to_numpy()).mean(1))>=abs(u.mean())-1e-14).sum() for size in [5000]*39+[4999])
 rows.append(dict(family='GSE199702',organ=organ,mean=u.mean(),lo=checkCI.ci_low,hi=checkCI.ci_high,p=(1+cnt)/200000,positive_strains=(u>0).sum(),positive_folds=(dif.groupby(t.fold).mean()>0).sum()))
print(save(rows,'organs').to_string(index=False))
o=read('paired_summary')
o=o[o.order!=0]
assert len(o)==40 and o.order.nunique()==2
o.groupby(['direction','order']).delta_centered_r.agg(['mean','median','min','max']).to_csv(out/'ARCHS4_order.csv')
lo=read('figure3d_revised_fold_scores')
lo=lo[lo.budget.isin([7,32])].pivot(index=['budget','fold'],columns='method',values='r')
print('low pair',lo.groupby(level=0).mean().to_string())
lo['difference']=lo['FlowTransOP unpaired']-lo.AutoTransOP
lo.to_csv(out/'pair_budgets.csv')
d=read('comparison_directions')
print(d.filter(like='weighted_raw').median())
d.filter(like='weighted_raw').describe().to_csv(out/'cross_cell.csv')
a=read('animal_scores').query("model_family=='raw_human_plsr'").copy()
a['sex']=a.characteristics_ch1.str.extract('Sex: ([MF])').fillna('all')
cols=['raw_mouse_orthologues','translated_orthologues','translated_all_genes']
contr=read('contrasts')
rows=[]
for tr,h in contr.groupby('treated',sort=False):
 ctrl=h.control.iloc[0]
 sub=a[a.mouse_treatment.isin([tr,ctrl])]
 mat=sub.pivot(index=['sample_id','mouse_treatment','sex'],columns='scoring_space',values=['predicted_nas_score','predicted_fibrosis_stage'])
 mask=mat.index.get_level_values('mouse_treatment')==tr
 sex=mat.index.get_level_values('sex')
 assert mask.sum()==h.n_treated.iloc[0] and (~mask).sum()==h.n_control.iloc[0]
 # Exact treatment-label permutations, within sex for GS-444217. Chow has a different induction schedule.
 if tr!='Chow reversal':
  sets=[list(itertools.combinations(np.where(sex==g)[0],sum(mask[sex==g]))) for g in sorted(set(sex))]
  choose=np.array([sum(c,()) for c in itertools.product(*sets)],dtype=int)
 for endpoint,block in h.groupby('endpoint',sort=False):
  V=mat[endpoint][cols].to_numpy()
  V=np.column_stack([V,V[:,1]-V[:,0]])
  obs=V[mask].mean(0)-V[~mask].mean(0)
  np.testing.assert_allclose(obs,block.set_index('scoring').loc[cols+['change_in_matched_gene_contrast'],'difference'],atol=1e-10)
  if tr!='Chow reversal':
   sums=V[choose].sum(1)
   diffs=sums/mask.sum()-(V.sum(0)-sums)/(~mask).sum()
   ps=(np.abs(diffs)>=np.abs(obs)-1e-11).mean(0)
  for j,label in enumerate(cols+['change_in_matched_gene_contrast']):
   ref=block.set_index('scoring').loc[label]
   rows.append(dict(family='drugs' if tr!='Chow reversal' else 'descriptive',arm=tr,endpoint=endpoint,score=label,difference=obs[j],lo=ref.lower,hi=ref.upper,allocations=len(choose) if tr!='Chow reversal' else 0,p=ps[j] if tr!='Chow reversal' else np.nan))
tab=save(rows,'MASH')
assert tab.p.notna().sum()==24
print(tab.iloc[:24][['arm','difference','p','adjusted']].round(6).to_string(index=False))


from scipy.stats import mannwhitneyu
a=read('animal_scores').query("model_family=='raw_human_plsr'")
history=[]
for tr,ctrl in [('GS-444217','Nlrp3 Control chow+placebo'),('Lanifibranor','CDAA-HFD vehicle')]:
 for space,block in a.groupby('scoring_space'):
  for score in ['predicted_nas_score','predicted_fibrosis_stage']:
   v=mannwhitneyu(block[block.mouse_treatment==tr][score],block[block.mouse_treatment==ctrl][score],alternative='less',method='asymptotic',use_continuity=True)
   history.append([tr,space,score,v.pvalue])
h=pd.DataFrame(history,columns=['arm','space','endpoint','nominal_p'])
h.to_csv(out/'legacy_MASH.csv',index=False)
print(h.to_string(index=False))
ab=read('TRANSACT').rename(columns={'test':'TRANSACT'})
for n in ['STRUCTURE','No_guidance']:
 ab=ab.merge(read(n)[['translation','fold','test']].rename(columns={'test':n}),on=['translation','fold'],validate='one_to_one')
a=ab.groupby('translation').mean(numeric_only=True)
print('common tasks',len(ab),a.shape, a.median().to_dict())
print('TRANSACT higher',[(q,(a.TRANSACT>a[q]).sum()) for q in ['STRUCTURE','No_guidance']])
a.to_csv(out/'guidance.csv')
legacy=[]
for col1,col2 in [('TRANSACT','No_guidance'),('No_guidance','Direct_pearson'),('No_guidance','shuffled X'),('TRANSACT','STRUCTURE')]:
 legacy.append([col1,col2,mannwhitneyu(ab[col1],ab[col2],method='asymptotic').pvalue,wilcoxon(a[col1],a[col2],method='exact').pvalue,mannwhitneyu(a[col1],a[col2]).pvalue])
pd.DataFrame(legacy,columns=['left','right','pooled_rank_sum','direction_signed_rank','direction_rank_sum']).to_csv(out/'guidance_diagnostics.csv',index=False)
print(legacy)


print(read("species_training_mean")[["mouse_training_mean","mouse_translation"]].mean())
