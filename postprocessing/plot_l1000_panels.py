from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter,MaxNLocator
root=Path(sys.argv[1]);out=Path(sys.argv[2])
cross=root/'cross_cell'
within=root/'within_cell'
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
def render4():
 cells=pd.read_csv(within/'cell_means.csv')
 bank=pd.read_csv(within/'bank_size/cell_curves.csv')
 order=['Random','Rank 4','Rank 3','Rank 2','Rank 1','Overlap']
 mapping=dict(zip(['existing_random_iter0','disjoint_rank4','disjoint_rank3','disjoint_rank2','disjoint_rank1','overlap_repeat0'],order))
 bank=bank.loc[bank.capacity.astype(str).isin(['4','16'])].copy()
 bank['bracket']=bank.partition.map(mapping);bank['baseline']='weighted_'+bank.capacity.astype(str)
 bank=bank.rename(columns={'raw_median':'pearson_flat','centered_median':'pearson_training_mean_removed'})
 r=cells.query("baseline=='reference'").groupby('bracket').train_gene_correlation.median().loc[order[:-1]]
 cells=pd.concat([cells,bank],ignore_index=True)
 methods={'reference':('FlowTransOP','#155b86'),'shuffled_x':('Shuffled-X','#c06c22'),
 'training_reference_weighted':('Weighted, all targets','#007967'),'target_training_mean':('Training mean','#646875'),
 'weighted_4':('Weighted, 4 targets','#80649d'),'weighted_16':('Weighted, 16 targets','#488996')}
 assert cells.groupby(['bracket','baseline']).size().eq(16).all()
 fig,axes=plt.subplots(2,2,figsize=(6.5,4.35),sharey='row',gridspec_kw={'width_ratios':[1,1.56]})
 fig.subplots_adjust(left=.085,right=.988,top=.835,bottom=.115,wspace=.07,hspace=.22)
 for i,(metric,ylabel) in enumerate([('pearson_flat','Raw pooled Pearson r'),('pearson_training_mean_removed','Centered pooled Pearson r')]):
  left,right=axes[i];shown=[m for m in methods if i==0 or m!='target_training_mean']
  for k,m in enumerate(shown):
   col=methods[m][1];sub=cells[cells.baseline==m].groupby('bracket')[metric]
   left.plot(r,sub.median().loc[order[:-1]],marker='o',ms=2.2,lw=1.05,color=col,ls='--' if m.startswith('weighted_') else '-')
   right.boxplot([sub.get_group(b).dropna() for b in order],positions=np.arange(6)+(k-(len(shown)-1)/2)*.76/len(shown),
    widths=.64/len(shown),patch_artist=True,manage_ticks=False,boxprops={'facecolor':col,'linewidth':.6,'alpha':.88},
    medianprops={'color':'black','lw':.8},whiskerprops={'lw':.55},capprops={'lw':.55},flierprops={'markersize':1.65,'markeredgewidth':.5})
  for ax in (left,right):grid(ax)
  left.set(xlabel='Median training-set gene correlation' if i else None,ylabel=ylabel,xlim=(-.035,.68))
  left.set_xticks([0,.2,.4,.6]);right.set_xticks(range(6),order);right.tick_params(axis='x',labelsize=7.6)
  if i:right.set_xlabel('Gene partition')
 for ax,letter in zip(axes[0],'AB'):ax.set_title(letter,pad=3)
 fig.legend(handles=[linekey(col,lab,ls='--' if m.startswith('weighted_') else '-',lw=1.9) for m,(lab,col) in methods.items()],loc='upper center',ncol=3,columnspacing=1.5,handlelength=1.8,bbox_to_anchor=(.52,1.01))
 save(fig,'Figure_4')
def supplement_cross(n,stem):
 d=pd.read_csv(cross/(stem+'.csv'));methods=list(d.columns[2:]);pair=d.groupby('translation')[methods].mean()
 names={'Direct copy':'Direct translation','Weighted 4':'Weighted, 4','Weighted 16':'Weighted, 16','Weighted Full':'Weighted, all',
 'Paired FlowTransOP':'Paired\nFlowTransOP','Paired shuffled-X':'Paired\nshuffled-X','Consensus decoder':'Consensus\ndecoder'}
 colors={'FlowTransOP':'#155b86','Paired FlowTransOP':'#155b86','Direct copy':'#bd742d','No guidance':'#b48e42','Consensus decoder':'#445b73',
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
def sample():
 d=pd.read_csv(within/'sample_specificity/cell_sample_specificity.csv')
 order=['random','disjoint_rank4','disjoint_rank3','disjoint_rank2','disjoint_rank1','overlap']
 fig,axs=plt.subplots(1,2,figsize=(6.5,2.77))
 fig.subplots_adjust(left=.094,right=.987,bottom=.22,top=.81,wspace=.38)
 for ax,key,label,ref,t in zip(axs,['raw_pairing_gain','correct_target_rank_within_dose_time'],['Gain in pooled Pearson r\nfrom correct matching','Matched target ranks higher\nat the same dose and duration'],[0,.5],'AB'):
  for method,lab,col in [('reference','FlowTransOP','#155b86'),('training_reference_weighted','Weighted, all targets','#007967')]:
   sub=d[d.baseline==method].groupby('bracket')[key];q=sub.quantile([.25,.75]).unstack().loc[order]
   ax.fill_between(range(6),q[.25],q[.75],alpha=.14,color=col,linewidth=0)
   ax.plot(range(6),sub.mean().loc[order],marker='o',ms=2.8,lw=1.05,color=col,label=lab)
  ax.axhline(ref,color='#646875',lw=1,ls='--',label='Training mean')
  ax.set_xticks(range(6),['Random','Rank 4','Rank 3','Rank 2','Rank 1','Overlap'],rotation=27,ha='right');ax.set_ylabel(label);ax.set_title(t,pad=1);grid(ax)
 axs[1].yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
 fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=3,columnspacing=1.3,handlelength=1.8)
 save(fig,'Figure_S20')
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
def timing():
 d=pd.read_csv(root/'timing/per_task.csv')
 fig,(a,b)=plt.subplots(1,2,figsize=(6.5,2.95),gridspec_kw={'width_ratios':[1.17,1]})
 fig.subplots_adjust(left=.09,right=.975,top=.86,bottom=.34,wspace=.53)
 handles=[]
 for batch,col in [(256,'#247a77'),(512,'#a44b25')]:
  s=d[d.batch==batch];a.scatter(s.n_train,s['first'],s=7,alpha=.53,color=col,edgecolors='none')
  handles.append(linekey(col,f'Batch {batch} (n = {len(s)})',marker='o',markersize=4,ls=''))
  for i,key in enumerate(['ae1','ae2','forward','reverse']):
   q=s[key].quantile([.25,.5,.75]).to_numpy()*(60 if i>=2 else 1);y=3-i+(.11 if batch==256 else -.11)
   b.plot([q[0],q[2]],[y,y],color=col,lw=2.2);b.scatter(q[1],y,color=col,s=15)
 a.set_title('A   Training one translator',pad=8);b.set_title('B   Training components',pad=8)
 a.set(xlabel='Training profiles per domain',ylabel='Two autoencoders +\nforward flow (min)',ylim=(0,None));grid(a)
 b.set(xscale='log',xlim=(3,1000),ylim=(-.5,3.5),xlabel='Seconds (log scale)');b.set_xticks([5,10,30,100,300,900],['5','10','30','100','300','900']);b.set_yticks([3,2,1,0],['Domain 1 AE','Domain 2 AE','Forward flow','Reverse flow']);b.grid(axis='x',alpha=.2)
 fig.legend(handles=handles,loc='lower center',ncol=2,bbox_to_anchor=(.5,.005))
 save(fig,'Figure_S24')
def random_landmarks():
    cell = pd.read_csv(within / "cell_means.csv")
    bank = pd.read_csv(within / "bank_size/cell_curves.csv", dtype={"capacity": str})
    bank = bank[(bank.partition == "existing_random_iter0") & bank.capacity.isin(["4", "16"])].copy()
    bank["bracket"] = "Random"
    bank["baseline"] = "weighted_" + bank.capacity
    bank = bank.rename(columns={"raw_median": "pearson_flat", "centered_median": "pearson_training_mean_removed"})
    cell = pd.concat([cell, bank], ignore_index=True)
    plot_methods = {"reference": ("FlowTransOP", "#155b86"), "shuffled_x": ("Shuffled-X", "#c06c22"),
                    "training_reference_weighted": ("Weighted, all targets", "#007967"),
                    "target_training_mean": ("Training mean", "#646875"), "weighted_4": ("Weighted, 4 targets", "#80649d"),
                    "weighted_16": ("Weighted, 16 targets", "#488996")}
    # Pair methods within each cell line on the original random-landmark regime.
    hard=cell[cell.bracket=="Random"].copy()
    cells=hard[hard.baseline=="reference"].sort_values("pearson_training_mean_removed").cell.tolist()
    fig,axes=plt.subplots(1,2,figsize=(8.8,5.8),sharey=True,sharex=True)
    for ax,metric,title in zip(axes,["pearson_flat","pearson_training_mean_removed"],["Raw pooled r","Centered pooled r"]):
        mat=hard.pivot(index="cell",columns="baseline",values=metric).loc[cells]
        y=np.arange(len(cells))
        ax.hlines(y,mat.min(axis=1),mat.max(axis=1),color="#c0c4c8",lw=1)
        for method,(name,color) in plot_methods.items():
            ax.scatter(mat[method],y,s=23,label=name,color=color)
        ax.axvline(0,lw=.7,color="#bdc1c3")
        ax.set_yticks(y,cells)
        ax.set_xlabel(title)
        ax.spines[["right","top"]].set_visible(False)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc="upper center",frameon=False)
    fig.tight_layout(rect=[0,0,1,.89])
    for ext in ["png","pdf"]:
        fig.savefig(out/f"Figure_S27.{ext}",dpi=200,bbox_inches="tight")
    plt.close(fig)

group = sys.argv[3] if len(sys.argv) > 3 else "revised"
if group != "supplement":
    render4()
if group != "main":
    for number, stem in [(25, "S1_banks"), (26, "S3_cross_cell_banks"), (28, "S4_banks")]:
        supplement_cross(number, stem)
    sample()
    capacity()
    timing()
    random_landmarks()
