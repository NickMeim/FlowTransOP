from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import to_rgba
import numpy as np,pandas as pd
from textwrap import fill
here=Path(__file__).resolve().parent
out=here/'outputs';out.mkdir(exist_ok=True)
def read(n):return pd.read_csv(here/'data'/f'{n}.csv')
blue,orange,gray,green='#066996','#C7551B','#647784','#007E72'
plt.rcParams.update({'font.size':10.2,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.8,'pdf.fonttype':42,'axes.axisbelow':True,'font.family':'DejaVu Sans'})
rng=np.random.default_rng(42)
def box(ax,i,y,c,width=.56):
 ax.boxplot(y,positions=[i],widths=width,showfliers=False,patch_artist=True,manage_ticks=False,boxprops=dict(facecolor=to_rgba(c,.1),color=c),medianprops=dict(color=c,linewidth=1.6),whiskerprops=dict(color=c),capprops=dict(color=c))
 ax.scatter(i+rng.uniform(-.11,.11,len(y)),y,s=17,color=c,edgecolor='white',linewidth=.35,zorder=4)
def grid(ax):ax.grid(axis='y',color='#e5e9ec',linewidth=.65)
def finish(fig,name,title,legend):
 fig.savefig(out/(name+'.pdf'))
 fig.savefig(out/(name+'.png'),dpi=400)
 fig.savefig(out/(name+'_preview.png'),dpi=85)
 with open(out/'legends.txt','a',encoding='utf8') as fp:fp.write(title+'\n'+legend+'\n\n')
 page=plt.figure(figsize=(8.27,11.69))
 page.text(.075,.935,title,fontsize=13,weight='bold',color='#103a52')
 im=plt.imread(out/(name+'.png'));height=7.1*im.shape[0]/im.shape[1]/11.69
 ax=page.add_axes([.071,.90-height,.858,height]);ax.imshow(im);ax.axis('off')
 page.text(.075,.88-height,fill(legend,94),fontsize=9.4,linespacing=1.22,va='top',fontfamily='DejaVu Serif')
 pdf.savefig(page,dpi=240);plt.close(page);plt.close(fig)
(out/'legends.txt').write_text('')
pdf=PdfPages(out/'ARCHS4_figures_calibrated.pdf')
a=read('Figure5CD')
def cd(axes):
 for ax in axes:grid(ax);ax.set_ylim(-.03,1.04);ax.set_yticks(np.arange(0,1.1,.2))
 ax,b=axes
 for i,k in enumerate(a.columns[1:5]):box(ax,i,a[k],blue)
 ax.set_xticks(range(4),['Human\nobserved','Human to\nmouse','Mouse\ndirect','Mouse\nobserved'],fontsize=9.6)
 ax.set_ylabel('Mouse identity score');ax.set_title('C   Liver species identity',loc='left',weight='bold',fontsize=12)
 for i,k in enumerate(a.columns[5:]):box(b,i,a[k],blue,.45)
 b.set_xticks([0,1],['Liver cosine','Liver rank']);b.axhline(.5,color='0.35',ls='--',lw=.9);b.set_ylabel('Pairwise concordance')
 b.set_title('D   Mouse tissue of origin',loc='left',weight='bold',fontsize=12)
def key(fig,names,colors,y):
 fig.legend([plt.Line2D([],[],marker='o',ms=6,ls='',color=c) for c in colors],names,ncol=len(names),loc='center',bbox_to_anchor=(.52,y),frameon=False,fontsize=10)
fig=plt.figure(figsize=(8.5,9.3))
q=read('Figure5AB')
def row(y):return [fig.add_axes([.076+.517*i,y,.394,.174]) for i in range(2)]
for j,(ax,m) in enumerate(zip(row(.797),['mean','total'])):
 grid(ax)
 for i,k in enumerate(['direct','cycle','translation','fixed_reference']):
  for dx,s,c in [(-.16,'human',blue),(.16,'mouse',orange)]:
   yy=q[(q.path==k)&(q.moment==m)&(q.target==s)].pearson
   assert len(yy)==10
   box(ax,i+dx,yy,c,.26)
 ax.set(ylim=(-.02,1.04),yticks=np.arange(0,1.1,.2),ylabel='Across-gene Pearson r')
 ax.set_xticks(range(4),['Reconstruction','Cycle','Translation','Liver reference'],size=8.6)
 ax.set_xlim(-.58,3.58)
 for tick,offset in zip(ax.get_xticklabels(),[-5,0,0,5]):tick.set_transform(tick.get_transform()+matplotlib.transforms.ScaledTranslation(offset/72,0,fig.dpi_scale_trans))
 ax.set_title(['A   Mean expression per gene','B   Total variance per gene'][j],weight='bold',loc='left',size=12)
key(fig,['Human target','Mouse target'],[blue,orange],.748)
cd(row(.511))
red='#ad4154'
key(fig,['Disease control','Treated'],[gray,red],.446)
animals=read('animal_scores').query("model_family=='raw_human_plsr'")
for i,(drug,l) in enumerate(zip(['GS-444217','Lanifibranor','Semaglutide','Chow reversal'],'EFGH')):
 control='CDAA-HFD vehicle' if i else 'Nlrp3 Control chow+placebo'
 left=.065+(i%2)*.505;bottom=.271-(i//2)*.201
 fig.text(left,bottom+.135,l+'   '+drug,weight='bold',size=12)
 for j,ep in enumerate(['predicted_nas_score','predicted_fibrosis_stage']):
  ax=fig.add_axes([left+j*.237,bottom,.182,.119]);grid(ax)
  for k,scale in enumerate(['raw_mouse_orthologues','translated_orthologues','translated_all_genes']):
   yy=animals[animals.scoring_space==scale]
   ctl=yy[yy.mouse_treatment==control][ep];tr=yy[yy.mouse_treatment==drug][ep]
   comp=read('contrasts').query('treated==@drug and endpoint==@ep and scoring==@scale').iloc[0]
   np.testing.assert_allclose([len(ctl),len(tr),ctl.mean(),tr.mean(),tr.mean()-ctl.mean()],[comp.n_control,comp.n_treated,comp.control_mean,comp.treated_mean,comp.difference],rtol=0,atol=1e-10)
   box(ax,k-.15,ctl,gray,.26);box(ax,k+.15,tr,red,.26)
  if not j:ax.set_ylabel('Animal PLSR score',size=9.5)
  ax.set(ylim=(0,3.8 if j else 8.5),yticks=[0,1,2,3] if j else [0,2,4,6,8])
  ax.set_xticks(range(3),['M','TM','TA'],size=9.5);ax.set_xlabel('Fibrosis' if j else 'MAS',labelpad=1.5)
  if i==1 and not j:ax.text(.5,.065,'M −0.718   TM −0.060',size=8,ha='center',transform=ax.transAxes)
fig.savefig(out/'Figure_5.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
finish(fig,'Figure_5','Figure 5. Mouse–human liver translation and intervention scores','A–B) Pearson correlations across genes for cohort means (A) and total variances (B). Translation compares 712 mouse liver profiles translated into human expression space with 424 observed human liver profiles, and vice versa. Samples are unpaired. Studies receive equal weight within species. Total predictive variance combines average conditional variance and variance of conditional means. Reconstruction uses the same species autoencoder. Cycle translates to the other species and back. Translation and Cycle use calibrated models with native feature order. Liver reference uses separate target liver studies alone. C) Position on the human (0) to mouse (1) liver axis. D) Concordance for distinguishing translated liver from non-liver profiles using cosine similarity to human liver or liver rank among seven tissues. The dashed line marks chance. Points in A–D denote checkpoints. E–H) Partial least squares regression (PLSR) scores for disease activity (MAS) and fibrosis from the separate intervention ensemble. M and TM use matched genes for observed mouse and translated human profiles. TA uses all translated human genes. F shows mean changes from vehicle. Each dot represents an animal per endpoint and method. Boxes show medians and interquartile ranges with 1.5-interquartile-range whiskers.')
g=read('S7')
fig,axes=plt.subplots(4,2,figsize=(8.2,8.15),sharey=True);fig.subplots_adjust(left=.12,right=.99,top=.925,bottom=.055,wspace=.16,hspace=.52)
for row,(k,label) in enumerate([('cycle','Per specimen'),('mean','Gene means'),('variance','Gene variances'),('translation','Matched genes')]):
 for j,s in enumerate(['human','mouse']):
  ax=axes[row,j];grid(ax)
  q=g[(g.source==s)&(g.metric==k)]
  for i,(v,c) in enumerate([('FlowTransOP',green),('permuted_both',gray)]):box(ax,i,q[v],c,.47)
  ax.set(ylim=(-.08,1.23),yticks=[0,.5,1]);ax.set_xticks([0,1],['FlowTransOP','Permuted both'])
  ax.plot([0,0,1,1],[1.045,1.08,1.08,1.045],color='.25',lw=.8);ax.text(.5,1.06,'**',ha='center',va='bottom')
  if j==0:ax.set_ylabel(label+'\nPearson r',fontsize=9.6)
  if row==0:ax.set_title(s.capitalize()+' source',weight='bold')
  if row==3:ax.set_title(['Human to mouse','Mouse to human'][j],weight='bold',fontsize=10.5)
fig.text(.032,.974,'A   Cycle consistency',weight='bold',size=13)
for ax in axes[2]:ax.tick_params(labelbottom=False)
fig.text(.032,.26,'B   Source-to-translation correlation',weight='bold',size=12)
finish(fig,'Figure_S7','Supplementary Figure S7. ARCHS4 validation','A) Cycle recovery in human and mouse validation profiles. Rows show mean per-specimen Pearson correlation and correlations across genes for cohort means and variances. The variance comparison uses mean conditional decoder variance and observed gene variance. B) Mean correlation between source and translated expression across 15,666 case-matched gene symbols. The calibrated FlowTransOP models use native order. Permuted both is the original two-domain permutation control, distinct from the guidance permutations in Figure S23. Each point represents a fold. Boxes show medians and interquartile ranges with 1.5-interquartile-range whiskers. ** Holm-adjusted p < 0.01 across eight paired one-sided Wilcoxon signed-rank tests. Overlapping training sets limit inference across folds.')
b=read('S8_S9');tests=read('S8_S9_tests')
def panel(ax,figid,metric,title,labels=False,compact=False):
 sel=b[(b.figure==figid)&(b.metric==metric)]
 dirs=['human','mouse'] if metric.startswith('pearson_') else ['h2m','m2h']
 grid(ax)
 colors={'Matched input':orange,'FlowTransOP':green,'Permuted both':gray}
 names=[k for k in colors if sel[k].notna().any()]
 for i,dr in enumerate(dirs):
  v=sel[sel.direction==dr]
  for dx,k in zip(np.linspace(-.24,.24,len(names)) if len(names)==3 else [-.14,.14],names):
   vals=v[k].values;assert len(vals)==10 and np.isfinite(vals).all()
   pos=i+dx;c=colors[k]
   ax.boxplot(vals,positions=[pos],widths=.184,manage_ticks=False,showfliers=False,patch_artist=True,boxprops=dict(facecolor=to_rgba(c,.13),color=c),medianprops=dict(color=c,linewidth=1.45),whiskerprops=dict(color=c),capprops=dict(color=c))
   ax.scatter(pos+rng.uniform(-.057,.057,len(vals)),vals,color=c,s=10 if compact else 17,edgecolor='white',linewidth=.24,zorder=3)
  p=tests[(tests.figure==figid)&(tests.metric==metric)&(tests.direction==dr)].holm.item()
  ax.text(i,.945,'***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'ns',ha='center',va='top',weight='bold',transform=ax.get_xaxis_transform(),fontsize=11)
 ax.set_xticks([0,1],['Human','Mouse'] if dirs[0]=='human' else ['Human → mouse','Mouse → human'],fontsize=8.5 if compact else 10)
 ax.set_xlim(-.48,1.48)
 lo,hi=ax.get_ylim();ax.set_ylim(min(0,lo),hi+.19*(hi-min(0,lo)))
 ax.set_title(title,loc='left',weight='bold',size=10 if compact else 12,pad=4)
 ax.tick_params(axis='y',labelsize=8.3 if compact else 10)
 if labels:ax.set_ylabel('MMD²')
fig=plt.figure(figsize=(8.3,7.1))
key(fig,['Matched input','FlowTransOP','Permuted both'],[orange,green,gray],.966)
panel(fig.add_axes([.105,.568,.865,.31]),'S8','latent','A   Latent space',True)
fig.text(.04,.458,'B   Expression space',weight='bold',size=12)
for i,(k,tit) in enumerate([('orthologues','Matched symbols'),('all_target_genes','All target genes')]):
 panel(fig.add_axes([.10+i*.483,.078,.396,.306]),'S8',k,tit,not i)
finish(fig,'Figure_S8','Supplementary Figure S8. ARCHS4 validation distributions','A) Squared maximum mean discrepancy (MMD²) between translated and observed target latent profiles, using 5,000 validation profiles per species and fold. B) Expression MMD² for decoded means across 15,666 matched symbols and across all target genes, using 10,000 profiles per species and fold. Matched input compares untranslated source and target profiles on matched symbols only. This reference is repeated in both expression panels. Lower values indicate closer distributions. Dots show folds. Boxes span the interquartile range with median lines and 1.5-interquartile-range whiskers. ** Holm-adjusted p < 0.01 across six paired one-sided Wilcoxon tests against the archived permuted-both control. Overlapping training sets limit inference across folds.')
fig=plt.figure(figsize=(8.6,9.1))
key(fig,['Matched input','FlowTransOP','Permuted both'],[orange,green,gray],.978)
for i,(k,title) in enumerate([('pearson_mu','A   Reconstruction · gene means (r)'),('pearson_var','Reconstruction · gene variances (r)'),('orthologues','B   MMD² · matched symbols'),('all_target_genes','MMD² · all target genes'),('latent','C   Latent centroid distance'),('centroid_euclidean','D   Expression centroid distance'),('centroid_cosine','Centroid cosine similarity'),('centroid_pearson','Centroid Pearson r'),('centroid_spearman','Centroid Spearman ρ'),('mean_top1_cosine','Nearest target · cosine similarity'),('mean_topk_cosine','Top 10 targets · mean cosine')]):
 col=i%2;row=i//2
 if i==10:col=0
 panel(fig.add_axes([.074+.493*col,.821-.155*row,.39,.099]),'S9',k,title,False,True)
fig.text(.565,.116,'Lower is better for distance and MMD².\nHigher is better for correlations and cosine.\n* Holm-adjusted p < 0.05',fontsize=9.5,va='top',linespacing=1.5)
finish(fig,'Figure_S9','Supplementary Figure S9. Held-out liver profiles','A) Reconstruction correlations across genes for observed means and variances versus reconstructed means and average conditional variances. B) Expression MMD² on matched symbols and all target genes. C) Euclidean distance between latent centroids. D) Expression centroid distances, similarities and nearest-target cosine similarities across all target genes. B–D use 10,000 profiles per species per fold from the liver-related test pools. The matched-input reference always uses matched symbols. Each dot represents a fold. Boxes show medians and interquartile ranges with 1.5-interquartile-range whiskers. * Holm-adjusted p < 0.05 across 22 paired one-sided Wilcoxon tests against the archived permuted-both control. Fold comparisons are descriptive because training sets overlap.')
g=read('paired_summary')
fig,axes=plt.subplots(1,2,figsize=(8.4,3.8),sharey=True);fig.subplots_adjust(left=.111,right=.985,top=.88,bottom=.15,wspace=.12)
for ax,s in zip(axes,['mouse_to_human','human_to_mouse']):
 y=g[(g.direction==s)&(g.order!=0)].pivot(index='fold',columns='order',values='delta_centered_r')
 grid(ax);ax.axhline(0,color='.32',lw=1,ls='--');ax.plot([0,1],y.values.T,lw=.85,color='#bbc7cd')
 for i,c in enumerate([blue,orange]):
  x=y.values[:,i];ax.scatter([i]*10,x,color=c,s=23,edgecolor='white',lw=.4,zorder=3)
  ax.hlines(x.mean(),i-.14,i+.14,color='black',lw=2,zorder=5)
  ax.text(i,.948,f'{x.mean():+.4f}'.replace('-','−'),transform=ax.get_xaxis_transform(),ha='center',color=c,weight='bold')
 ax.set_xlim(-.35,1.35);ax.set_xticks([0,1],['Shuffle 1701','Shuffle 1702']);ax.set_title(s.replace('_',' ').capitalize(),weight='bold')
 ax.set_ylim(-.105,.195)
axes[0].set_ylabel('Change in centered Pearson r\n(shuffled − native order)')
finish(fig,'Figure_S23','Supplementary Figure S23. ARCHS4 feature order','Each dot shows the difference in mean centered source-to-translation Pearson correlation after changing mouse gene order only in the TRANSACT guidance calculation. The native and permuted models share the calibrated bandwidth for each fold. Lines join the same fold across the two orders. Black bars and labels give ten-fold means. Each fold uses the same 1,286 mouse or 424 human liver inputs. The two fixed orders support a descriptive sensitivity analysis.')
g=read('S30')
fig,axes=plt.subplots(1,2,figsize=(8.5,4));fig.subplots_adjust(left=.105,right=.985,top=.77,bottom=.115,wspace=.29)
for j,(ax,k,lim) in enumerate(zip(axes,['mean_rms_pct','total_rms_pct'],[85,180])):
 grid(ax);ax.set_ylim(0,lim);ax.set_ylabel('RMS spread (% of observed human)',size=9.5)
 for i,t in enumerate(['heart','kidney','liver']):
  for v,c,off in [('AE',gray,-.19),('calibrated',blue,.19)]:
   y=g[(g.tissue==t)&(g.variant==v)][k];box(ax,i+off,y,c,.3)
   ax.text(i+off,y.max()+lim*.032,f'{y.mean():.1f}',ha='center',color=c,size=9,weight='bold')
 ax.set_xticks(range(3),['Heart','Kidney','Liver']);ax.set_title(['A   Conditional means','B   Total predictive spread'][j],weight='bold',size=11.5)
 if j:ax.axhline(100,color='.25',ls='--',lw=.9)
fig.legend([plt.Line2D([],[],marker='o',ls='',color=c) for c in [gray,blue]],['Human reconstruction','Mouse-to-human translation'],ncol=2,loc='upper center',frameon=False)
finish(fig,'Figure_S30','Supplementary Figure S30. Within-tissue variability','A) Variation across conditional mean profiles. B) Total predictive variance adds the average conditional variance to the variance of the conditional means. Each panel shows the square root of the mean gene-wise variance across 15,666 matched genes, relative to observed human profiles of the same tissue. The axes differ. The dashed line denotes 100%. The analysis includes 116 mouse profiles per tissue and 42 human heart, 35 kidney and 36 liver profiles. Human studies differ in composition and include autoencoder training specimens. Dots denote folds, numbers show means, and boxes show medians and interquartile ranges with 1.5-interquartile-range whiskers. Predictive spread alone does not establish individual accuracy.')
fig=plt.figure(figsize=(8.27,11.69))
fig.text(.065,.935,'ARCHS4 supporting statistics',weight='bold',size=17,color='#103a52')
fig.text(.065,.89,'Matched tissues in GSE199702',weight='bold',size=13)
def table(y,cols,rows,widths):
 ax=fig.add_axes([.065,y,.87,.032*(len(rows)+1)]);ax.axis('off')
 t=ax.table(cellText=rows,colLabels=cols,loc='center',bbox=[0,0,1,1],cellLoc='center',colWidths=widths)
 t.auto_set_font_size(False);t.set_fontsize(9.3)
 for (r,c),cell in t.get_celld().items():
  cell.set_linewidth(.5);cell.set_edgecolor('white')
  cell.set_facecolor('#175572' if r==0 else ('#e8f1f5' if r%2 else '#f3f6f7'))
  if r==0:cell.set_text_props(color='white',weight='bold')
  if c==0:cell.set_text_props(ha='left')
o=read('organs')
table(.773,['Liver minus','Mean Δ','95% interval','Holm p','Strains > 0','Folds > 0'],[[r.organ.capitalize(),f'{r.mean:.5f}',f'{r.lo:.5f} to {r.hi:.5f}',f'{r.adjusted:.5f}',str(r.positive_strains)+'/58',str(r.positive_folds)+'/10'] for r in o.itertuples()],[.19,.13,.245,.13,.16,.145])
def note(y,s):fig.text(.065,y,fill(s,96),va='top',fontsize=10.4,fontfamily='DejaVu Serif',linespacing=1.36)
note(.753,'Cosine similarity to the human liver centroid was slightly higher on average for translated liver than for heart or kidney. Both contrasts were positive in six of ten checkpoints. Averages over both sexes and ten checkpoints gave one contrast per strain. Intervals use 10,000 strain bootstrap samples. Two-sided sign-flip tests used 199,999 random assignments plus the observed assignment, with Holm correction across the two tissues. Inference is conditional on the fitted checkpoints.')
fig.text(.065,.60,'Feature order and centered source-profile correlation',weight='bold',size=13)
g=read('paired_summary')
rr=[]
for s in ['mouse_to_human','human_to_mouse']:
 for k in [1701,1702]:
  h=g[(g.direction==s)&(g.order==k)]
  rr.append([s.replace('_',' ').capitalize(),str(k),*[f'{j:.4f}'.replace('-','−') for j in [h.centered_r_native.mean(),h.centered_r.mean(),h.delta_centered_r.mean(),h.delta_centered_r.min(),h.delta_centered_r.max()]]])
table(.42,['Direction','Order','Native','Shuffled','Mean Δ','Min Δ','Max Δ'],rr,[.25,.1,.13,.13,.13,.13,.13])
note(.40,'These are the curated liver comparisons in Figure S23. Each change is the shuffled result minus its matched native-order result. All ten folds reuse the same two orders, so a fold count cannot be interpreted as the number of independent permutations.')
fig.text(.065,.295,'Figure 5 and the intervention study',weight='bold',size=13)
note(.27,'Across ten checkpoints, the mean species-axis score was 0.066 for observed human liver and 0.606 after translation to mouse. The fixed mouse training mean scored 0.604. The shift alone provides limited evidence of specimen-specific translation. Mean liver concordance was 0.541 by cosine similarity and 0.655 by rank. The median of fold-specific median ranks for translated mouse liver was second among seven tissues.')
note(.145,'The retrospective intervention scores come from a separate ensemble. Figure 5E–H and Supplementary Table S4 retain those estimates. Tables S1–S3 concern L1000 and are unchanged.')
pdf.savefig(fig);plt.close(fig);pdf.close()
