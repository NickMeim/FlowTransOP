from pathlib import Path
import numpy as np,pandas as pd,subprocess,sys,os,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
here=Path(__file__).resolve().parent
out=here/'outputs'
out.mkdir(exist_ok=True)
d=pd.read_csv(here/'figure3'/'S29_direction_scores.csv')
d['delta']=d.weighted_raw_original-d.weighted_raw_restricted
d=d.sort_values('delta').reset_index(drop=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'axes.labelsize':8.6,
 'axes.titlesize':9.2,'axes.titleweight':'bold','axes.titlelocation':'left','axes.spines.right':False,
 'axes.spines.top':False,'axes.linewidth':.65,'xtick.labelsize':7.8,'ytick.labelsize':7.8,
 'xtick.major.size':2.8,'ytick.major.size':2.8,'legend.fontsize':8,'pdf.fonttype':42,
 'axes.axisbelow':True,'legend.frameon':False})
def save(fig,name):
 for ext in ('png','pdf'):fig.savefig(out/(name+'.'+ext),dpi=420,facecolor='white')
 plt.close(fig)
def grid(ax):ax.grid(axis='y',color='#e5e8e9',linewidth=.45)
def linekey(color,label,**kwargs):return Line2D([],[],color=color,label=label,**kwargs)
def supplement_cross(n,stem):
 d=pd.read_csv(cross/(stem+'.csv'));methods=list(d.columns[2:]);pair=d.groupby('translation')[methods].mean()
 names={'Weighted 4':'Weighted, 4','Weighted 16':'Weighted, 16','Weighted Full':'Weighted, all',
 'Paired FlowTransOP':'Paired\nFlowTransOP','Paired shuffled-X':'Paired\nshuffled-X','Consensus decoder':'Consensus\ndecoder'}
 colors={'FlowTransOP':'#155b86','Paired FlowTransOP':'#155b86','Direct translation':'#bd742d','No guidance':'#b48e42','Consensus decoder':'#445b73',
 'Weighted 4':'#9eb9a8','Weighted 16':'#4c9d80','Weighted Full':'#007967','Paired shuffled-X':'#626875','Shuffled-X':'#626875'}
 fig,axes=plt.subplots(1,2,figsize=(6.5,3.05),sharey=True)
 fig.subplots_adjust(left=.085,right=.99,top=.875,bottom=.34,wspace=.12)
 a,b=axes;x=np.arange(len(methods))
 bp=a.boxplot([d[m] for m in methods],patch_artist=True,positions=x,widths=.52,medianprops={'color':'white','lw':1.1},flierprops={'markersize':2.3})
 for m,box in zip(methods,bp['boxes']):box.set_facecolor(colors[m])
 for _,row in pair.iterrows():b.plot(x,row,color='#a3aab0',lw=.55,alpha=.72)
 for j,m in enumerate(methods):b.scatter([j]*len(pair),pair[m],s=9,color=colors[m],zorder=3)
 for ax,title in zip(axes,['A   Individual folds','B   Mean by translation direction']):
  grid(ax);ax.set_title(title,pad=6);ax.set_xticks(x,[names.get(m,m) for m in methods],rotation=43,ha='right',rotation_mode='anchor')
  ax.set(xlim=(-.55,len(x)-.45),ylim=(min(-.05,d[methods].min().min()-.025),1))
 a.set_ylabel('Raw pooled Pearson r')
 save(fig,'Figure_S'+str(n))
def capacity():
 d=pd.read_csv(cross/'cross_cell_curve_summary.csv')
 flow=pd.read_csv(cross/'figure3a_banks.csv').groupby('translation')['FlowTransOP'].mean().median()
 fig,axs=plt.subplots(1,2,figsize=(6.5,2.8),sharey=True)
 fig.subplots_adjust(left=.087,right=.985,bottom=.21,top=.96,wspace=.18)
 for ax,m in zip(axs,['raw','centered']):
  q=d[d.metric==m].set_index('quantile')[[str(i) for i in [1,4,16,64,256]]+['Full']]
  x=np.arange(1,7)
  ax.fill_between(x,q.loc[.25],q.loc[.75],color='#b6dacf')
  ax.plot(x,q.loc[.5],'o-',color='#007967',ms=3,label='TRANSACT weighted')
  if m=='raw':
   ax.axhline(flow,color='#155b86',ls='--',lw=1,label='FlowTransOP');ax.scatter([0],[flow],s=12,color='#155b86')
   ax.legend(loc='lower right',fontsize=7.8)
  grid(ax);ax.set_xticks(range(7),['0','1','4','16','64','256','Full']);ax.set_ylabel(m.title()+' pooled Pearson r')
 fig.supxlabel('Target profiles available for inference-time averaging',fontsize=8.7,y=.035)
 save(fig,'Figure_S21')

cross=here/'figure3'
capacity()
for n,stem in [(25,'S1_banks'),(26,'S3_cross_cell_banks'),(28,'S4_banks')]:supplement_cross(n,stem)
fig,(a,b)=plt.subplots(1,2,figsize=(6.5,4.35),gridspec_kw={'width_ratios':[1.01,1]})
fig.subplots_adjust(left=.18,right=.987,bottom=.15,top=.81,wspace=.21)
lab=['Original rows','Original, unique IDs','Strict exclusion']
cols=['#155b86','#d88017','#007967']
markers=['o','^','s']
idx=np.arange(16)
for ax in (a,b):
 ax.set_ylim(-.7,15.7)
 ax.set_yticks(idx)
 ax.tick_params(axis='y',length=0,labelsize=7.6)
 ax.spines['left'].set_visible(False)
 ax.grid(axis='y',lw=.45,color='#dde4e7')
a.set_yticklabels(d.translation.str.replace(' to ',' → ',regex=False))
b.set_yticklabels([])
a.set_title('A   Full-bank prediction',pad=8)
b.set_title('B   Change after exclusion',pad=8)
a.hlines(idx,d.weighted_raw_restricted,d.weighted_raw_original,lw=1,color='#637682')
for k,c,mark,off,l in zip(['original','unique','restricted'],cols,markers,[.18,0,-.18],lab):
 a.scatter(d['weighted_raw_'+k],idx+off,marker=mark,color=c,s=14,edgecolor='white',linewidth=.25,label=l,zorder=3)
a.set_xlim(.24,.68);a.set_xticks([.3,.4,.5,.6]);a.set_xlabel('Raw pooled Pearson r')
b.axvline(0,color='#65737b',lw=.8)
b.hlines(idx,-d.delta,0,lw=1.1,color='#7b9fa4')
b.scatter(-d.delta,idx,s=16,c=cols[2],marker='s',edgecolors='white',lw=.3,zorder=3)
b.set_xlim(-.0135,.0006);b.set_xticks([-.012,-.008,-.004,0],['−0.012','−0.008','−0.004','0'])
b.set_xlabel('Strict minus original r')
fig.legend(loc='upper center',ncol=3,fontsize=8.5,handletextpad=.2,columnspacing=1.4,bbox_to_anchor=(.5,1.005))
save(fig,'Figure_S29')