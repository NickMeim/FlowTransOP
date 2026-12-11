from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import sys
inputs = Path(sys.argv[1]) / 'liver'
out = Path(sys.argv[2])
out.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':7.8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'axes.titlesize':9,'axes.labelsize':8.1,'axes.linewidth':.65,'font.family':'DejaVu Sans','axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42})
fig = plt.figure(figsize=(6.50,6.45),layout='constrained')
grid = fig.add_gridspec(5,2,height_ratios=[1,1,.12,1,1],hspace=.045,wspace=.045)
human, mouse = '#196987', '#bb6534'
def keys(labels,colors):
    return [Line2D([],[],marker='o',ms=3.7,color=c,ls='',label=l) for l,c in zip(labels,colors)]
def plot_group(ax,x,values,color,width=.23):
    values=np.asarray(values,dtype=float)
    ax.boxplot(values,positions=[x],widths=width,patch_artist=True,showfliers=False,
               boxprops=dict(facecolor=color+'18',edgecolor=color),medianprops=dict(color=color,linewidth=1.05),
               whiskerprops=dict(color=color),capprops=dict(color=color),manage_ticks=False)
    ax.scatter(x+np.linspace(-width*.33,width*.33,len(values)),values,color=color,s=6.2,alpha=.80,zorder=3,linewidths=0)
def style(ax,labels):
    ax.set_xticks(range(len(labels)),labels)
    ax.set_xlim(-.55,len(labels)-.45)
    ax.tick_params(axis='x',length=0,pad=2)
    ax.grid(axis='y',alpha=.15)
    ax.set_axisbelow(True)
def title(ax,letter,label):
    ax.set_title(letter+'   '+label,loc='left',fontweight='bold',pad=4)
moments=pd.read_csv(inputs/'moments.csv')
for i,(moment,label) in enumerate([('mean','Mean expression per gene'),('total','Total variance per gene')]):
    ax=fig.add_subplot(grid[0,i])
    for j,path in enumerate(['direct','cycle','translation','fixed_reference']):
        for target,dx,color in [('human',-.15,human),('mouse',.15,mouse)]:
            v=moments.query('moment==@moment and target==@target and path==@path').sort_values('fold')
            assert len(v)==10
            plot_group(ax,j+dx,v.pearson,color)
    style(ax,['Direct','Cycle','One-way','Fixed liver'])
    ax.set(ylabel='Across-gene Pearson r',ylim=(-.02,1.04))
    title(ax,'AB'[i],label)
    ax.legend(handles=keys(['Human target','Mouse target'],[human,mouse]),loc='lower left',frameon=False,ncol=2,fontsize=7.1,handletextpad=.1,columnspacing=.45,borderaxespad=.12,handlelength=1.0)
ax=fig.add_subplot(grid[1,0])
d=pd.read_csv(inputs/'species.csv')
for j,(source,path) in enumerate([('human','observed'),('human','translation'),('mouse','reconstruction'),('mouse','observed')]):
    plot_group(ax,j,d.query('source==@source and path==@path').sort_values('fold').study_balanced_mean,human,.40)
style(ax,['Human\nobserved','Human to\nmouse','Mouse\ndirect','Mouse\nobserved'])
ax.set(ylabel='Mouse identity score',ylim=(-.05,1.05))
title(ax,'C','Liver species identity')
ax=fig.add_subplot(grid[1,1])
d=pd.read_csv(inputs/'tissue_equal_weight.csv').sort_values('fold')
for j,col in enumerate(['cosine_auc','rank_auc']):plot_group(ax,j,d[col],human,.38)
style(ax,['Liver cosine','Liver rank'])
ax.axhline(.5,ls='--',color='#777777',lw=.8)
ax.set(ylabel='Pairwise concordance',ylim=(0,1.05))
title(ax,'D','Mouse tissue of origin')
legend_ax=fig.add_subplot(grid[2,:])
legend_ax.axis('off')
legend_ax.legend(handles=keys(['Disease control','Treated'],['#697781','#a44956']),loc='center',ncol=2,frameon=False,fontsize=8,handlelength=1)
for k,(filename,drug,control) in enumerate([('mouse_nlrp3','GS-444217','Nlrp3 Control chow+placebo'),('mouse_cdaa_lanifibranor','Lanifibranor','CDAA-HFD vehicle'),('additional','Semaglutide','CDAA-HFD vehicle'),('additional','Chow reversal','CDAA-HFD vehicle')]):
    sub=grid[3+k//2,k%2].subgridspec(1,2,wspace=.03)
    d=pd.read_csv(inputs/'animal_scores.csv').query("model_family=='raw_human_plsr'")
    for h,(endpoint,label) in enumerate([('predicted_nas_score','MAS'),('predicted_fibrosis_stage','Fibrosis')]):
        ax=fig.add_subplot(sub[0,h])
        for j,space in enumerate(['raw_mouse_orthologues','translated_orthologues','translated_all_genes']):
            part=d[d.scoring_space==space]
            for arm,dx,color in [(control,-.16,'#697781'),(drug,.16,'#a44956')]:
                values=part[part.mouse_treatment==arm].sort_values('sample_id')[endpoint]
                assert len(values)==(5 if k==0 and arm==control else 9 if k>=2 and arm==drug else 10)
                plot_group(ax,j+dx,values,color,.26)
        style(ax,['M','TM','TA'])
        if h==0:
            title(ax,'EFGH'[k],drug)
            ax.set_ylabel('Animal PLSR score')
        ax.set_xlabel(label)
        if drug == 'Lanifibranor' and label == 'MAS':
            shifts = []
            for space in ('raw_mouse_orthologues', 'translated_orthologues'):
                group = d[d.scoring_space == space].groupby('mouse_treatment')[endpoint].mean()
                shifts.append(group[drug] - group[control])
            ax.text(.5, .04, f'M {shifts[0]:+.3f}   TM {shifts[1]:+.3f}', transform=ax.transAxes,
                    ha='center', va='bottom', fontsize=6.8)

        ax.set_ylim((0,8.5) if h==0 else (0,3.8))
        ax.set_yticks([0,2,4,6,8] if h==0 else [0,1,2,3])

fig.savefig(out/'Figure_5.pdf',facecolor='white')
fig.savefig(out/'Figure_5.png',dpi=420,facecolor='white')
