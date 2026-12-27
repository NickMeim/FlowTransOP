"""Reproduce the coefficient, guidance and intervention sensitivity analyses."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import gammaln
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
here=Path(__file__).resolve().parent
data=here/'data'
out=here/'outputs';out.mkdir(exist_ok=True)
def read(n):return pd.read_csv(data/(n+'.csv'))
def save(df,n):df.to_csv(out/(n+'.csv'),index=False)
l=read('L1000_summary');a=read('ARCHS4_summary');h=read('ARCHS4_history')
l['panel']=np.select([l.task.str.contains('rank1'),l.task.str.contains('random')],['Strong disjoint','Random'],'A375 and HT29')
l['cell']=l.task.str.split('_').str[0]
l['group']=np.where(l.control=='native',l.coefficient.astype(str),l.control)
n=l.query("control=='native'").copy()
metrics=['raw_r','centered_r','correct_target_win','variance_ratio','rmse']
assert len(l)==466 and len(n)==450 and len(a)==15 and len(h)==900
assert n.groupby(['task','direction']).coefficient.nunique().eq(5).all()
assert l.groupby(['task','direction'])[['initial','seed','ae_seeds']].nunique().eq(1).all().all()
assert a.groupby('fold').coefficient.nunique().eq(5).all()
assert h.groupby(['fold','direction','epoch']).order_hash.nunique().eq(1).all()
assert h.groupby(['fold','direction','coefficient']).batches.sum().eq(4680).all()
q=l[l.task.isin(l.query("control=='row'").task)&l.group.isin(['row','constant','0.01','0.0'])].copy()
assert len(q)==32 and q.groupby(['task','direction']).group.nunique().eq(4).all()
save(n.groupby(['panel','coefficient'])[metrics].mean().reset_index(),'S31_L1000_means')
save(q.groupby(['panel','group'])[metrics].mean().reset_index(),'S32_guidance_means')
save(q,'S32_directional_results')
save(a.groupby('coefficient').mean(numeric_only=True).reset_index(),'S31_ARCHS4_means')
save(h[h.epoch>=26].groupby(['coefficient','direction']).weighted_ratio.median().reset_index(),'ARCHS4_loss_ratios')
# Resample animals within arms. Use identical draws for all scores, including shared vehicle controls.
animals=read('animal_scores').query("model_family=='raw_human_plsr'")
rng=np.random.default_rng(20261226)
draws={}; rows=[]
for c in read('contrasts').itertuples():
 if c.scoring=='change_in_matched_gene_contrast':continue
 sets=[]
 for group in [c.treated,c.control]:
  d=animals[(animals.mouse_treatment==group)&(animals.scoring_space==c.scoring)].sort_values('sample_id')
  assert d.sample_id.is_unique
  key=tuple(d.sample_id)
  if key not in draws:draws[key]=rng.integers(len(d),size=(10000,len(d)))
  v=d[c.endpoint].to_numpy()
  sets.append(np.vstack([v,v[draws[key]]]))
 x,y=sets;nx,ny=x.shape[1],y.shape[1]
 assert (nx,ny)==(c.n_treated,c.n_control)
 df=nx+ny-2
 j=np.exp(gammaln(df/2)-.5*np.log(df/2)-gammaln((df-1)/2))
 sd=np.sqrt(((nx-1)*x.var(1,ddof=1)+(ny-1)*y.var(1,ddof=1))/df)
 diff=x.mean(1)-y.mean(1)
 assert abs(diff[0]-c.difference)<1e-10
 g=np.divide(diff*j,sd,where=sd>1e-12,out=np.full_like(sd,np.nan))
 low,high=np.nanpercentile(g[1:],[2.5,97.5])
 rows.append(dict(treatment=c.treated,endpoint='MAS' if 'nas' in c.endpoint else 'Fibrosis',scoring=c.scoring,n_treated=nx,n_control=ny,delta=diff[0],pooled_sd=sd[0],g=g[0],lo=low,hi=high,valid=int(np.isfinite(g[1:]).sum())))
effects=pd.DataFrame(rows);assert len(rows)==24
save(effects,'S5_standardized_scores')

from matplotlib.backends.backend_pdf import PdfPages
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'axes.axisbelow':True})
colors=['#086998','#bd5017','#007b68','#75549b']
def axes(ax,i,title):
 ax.set_title('  '+title,loc='left',pad=10,fontsize=11,weight='bold',color='#17354b')
 ax.text(-.134,1.055,'ABCDEF'[i],transform=ax.transAxes,weight='bold',fontsize=14)
 ax.grid(axis='y',color='#dfe6ea')
 ax.tick_params(length=2)
def export(fig,name):
 fig.savefig(out/(name+'.png'),dpi=360)
 fig.savefig(out/(name+'.png.preview.png'),dpi=85)
 pdf.savefig(fig);plt.close(fig)
with PdfPages(out/'FlowTransOP_Sensitivity_Figures.pdf') as pdf:
 fig,axs=plt.subplots(3,2,figsize=(8.5,8.35));fig.subplots_adjust(left=.093,bottom=.073,right=.98,top=.95,hspace=.57,wspace=.31)
 for i,(ax,title,key) in enumerate(zip(axs.flat,['L1000 centered Pearson r','L1000 target win fraction','L1000 variance ratio','ARCHS4 cycle Pearson r','Human to mouse species score','Tissue concordance'],['centered_r','correct_target_win','variance_ratio',None,None,None])):
  axes(ax,i,title)
  if i<3:
   lines=[(label,n[n.panel==panel].groupby('coefficient')[key].mean()) for label,panel in zip(['Strong','Random','Cross-cell'],['Strong disjoint','Random','A375 and HT29'])]
  else:
   cols=[['human_cv_cycle_raw','mouse_cv_cycle_raw','human_cv_cycle_centered','mouse_cv_cycle_centered'],['human_translation_mouse_axis'],['macro_cosine_auc','macro_rank_auc']][i-3]
   labels=[['Human','Mouse','Human centered','Mouse centered'],['Translated'],['Cosine','Rank']][i-3]
   lines=[(label,a.groupby('coefficient')[col].mean()) for label,col in zip(labels,cols)]
  for j,(label,vals) in enumerate(lines):
   ax.plot(range(5),vals,'o^sD'[j]+('-' if j<2 else '--'),lw=1.8,color=colors[j%2 if i==3 else j],label=label,ms=5)
  ax.set_xticks(range(5),['0','0.0001','0.001','0.01','0.1'])
  if i>=4:ax.set_xlabel('Structural coefficient')
  if i==0:ax.legend(frameon=False,fontsize=9,loc='lower right',bbox_to_anchor=(1,.105),ncol=3,handlelength=1.1,columnspacing=.6,handletextpad=.3)
  if i==3:ax.legend(frameon=False,fontsize=8,ncol=2,loc='center',columnspacing=.7,handlelength=1.4)
  if i==5:ax.legend(frameon=False,fontsize=9,loc='best',ncol=2)
  if i in (0,2):ax.set_ylim(bottom=-.02)
  if i==5:ax.set_ylim(0,1.02)
 export(fig,'S31')
 fig,axs=plt.subplots(2,2,figsize=(8.5,6.1));fig.subplots_adjust(left=.093,bottom=.16,right=.98,top=.92,hspace=.49,wspace=.31)
 for i,ax in enumerate(axs.flat):
  panel=['Strong disjoint','Random'][i//2]
  axes(ax,i,panel+' panels')
  vals=q[q.panel==panel].pivot(index=['task','direction'],columns='group',values=['centered_r','correct_target_win'][i%2])[['0.01','row','constant','0.0']]
  for j,((task,direction),v) in enumerate(vals.iterrows()):
   ax.plot(range(4),v,'o^sD'[j]+'-',color=colors[j],alpha=.76,lw=1.2,ms=5,label=task.split('_')[0]+' '+'panel '+str(direction).replace('to',' to '))
  ax.set_xticks(range(4),['TRANSACT','Shuffled','Constant','None'],fontsize=9)
  ax.set_ylabel(['Centered Pearson r','Target win fraction'][i%2])
  ax.axhline([0,.5][i%2],ls=':',color='#434d56',lw=1)
 fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=2,fontsize=9)
 export(fig,'S32')
