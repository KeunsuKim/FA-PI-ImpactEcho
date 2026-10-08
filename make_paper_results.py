"""Build the Dorafshan (public bridge-deck) tables and figures of the manuscript.

--source reference  uses the reported values in reference/ (no training needed)
--source results    uses your own runs in results/paper/ (never mixed with reference values)

Outputs (in --output, default paper_outputs/<source>/):
  table4_bridge_deck_binary.csv        Table 4 (Original + noise-type means, 4 metrics)
  tableS1..S4_*.csv                    Tables S1-S4, public bridge-deck section (mean +- SD, ddof=0)
  table5_n_sensitivity_dorafshan.csv   Table 5, public bridge-deck columns
  figure4_dorafshan.{pdf,png}          Figure 4, public bridge-deck row
  figure5_bandwidth_dorafshan.{pdf,png} Figure 5(b)
Items whose inputs are incomplete are reported and skipped.
"""
from pathlib import Path
import argparse,os
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'cache'/'matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
CONDS=['Clean']+[f'{m}_{s}dB' for m in ('Gaussian','Harmonic','Harmonic_Gaussian') for s in (20,10,5,0)]
LABEL={'Clean':'Original signals',**{f'Gaussian_{s}dB':f'Gaussian {s} dB' for s in (20,10,5,0)},
    **{f'Harmonic_{s}dB':f'Sinusoidal {s} dB' for s in (20,10,5,0)},**{f'Harmonic_Gaussian_{s}dB':f'Mixed {s} dB' for s in (20,10,5,0)}}
MODELS={'FA-PI-Softmax':'FA-PI','FFT-Softmax':'FFT','Smoothed-FFT-Softmax':'Smoothed FFT','CWT-Softmax-Magnitude':'CWT'}
PAPER_NAME={'FA-PI':'FA-PI–Softmax','FFT':'FFT–Softmax','Smoothed FFT':'Smoothed-FFT–Softmax','CWT':'CWT–Softmax'}
METRICS={'Accuracy':'accuracy','Precision_Macro':'macro_precision','Recall_Macro':'macro_recall','F1_Macro':'macro_f1'}
NS=[200,300,400,500,600,1000]
SIGMAS=[0.005,0.01,0.05,0.1,0.5,1.0]
BLOCKS={'Original signals':['Clean'],'Gaussian noise':[c for c in CONDS if c.startswith('Gaussian')],
    'Sinusoidal interference':[c for c in CONDS if c.startswith('Harmonic_') and 'Gaussian' not in c],
    'Mixed noise':[c for c in CONDS if c.startswith('Harmonic_Gaussian')]}
STYLES={'FA-PI':dict(color='#D57A88',marker='o',linestyle='-',filled=True),
    'FFT':dict(color='#2A8C82',marker='s',linestyle='--',filled=True),
    'Smoothed FFT':dict(color='#8065A8',marker='^',linestyle='-.',filled=False),
    'CWT':dict(color='#3366A6',marker='D',linestyle='--',filled=False)}
RC={'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'mathtext.fontset':'cm','pdf.fonttype':42}

def style(m):
    s=STYLES[m]
    return dict(color=s['color'],marker=s['marker'],linestyle=s['linestyle'],linewidth=1.8,markersize=5.8,markeredgewidth=1.1,
        markerfacecolor=s['color'] if s['filled'] else 'white',markeredgecolor=s['color'])

# ---------- loading: one long table per item, from reference/ or results/paper/ ----------
def load_metrics(source,results):
    """Per (Model, condition): mean and SD (ddof=0) of the five fold models' test metrics at N=500."""
    if source=='reference':return pd.read_csv(ROOT/'reference/metrics_n500.csv')
    files=[results/'fapi/n0500'/c/'fold_results.csv' for c in CONDS]+[results/'fft/n0500'/c/'fold_results.csv' for c in CONDS]+\
        [results/'cwt/all'/c/'fold_results.csv' for c in CONDS]
    missing=[f for f in files if not f.exists()]
    if missing:raise FileNotFoundError(f'{len(missing)} fold_results.csv missing, e.g. {missing[0]}')
    f=pd.concat([pd.read_csv(p).assign(Test_Condition=p.parent.name) for p in files],ignore_index=True)
    f=f.rename(columns={f'Test_{k}':k for k in ['Precision_Macro','Recall_Macro','F1_Macro']}|{'Test_Acc':'Accuracy'})
    g=f.groupby(['Model','Test_Condition'])
    if not g.size().eq(5).all():raise ValueError('Each method/condition needs exactly five folds')
    return g[list(METRICS)].mean().add_suffix('_Mean').join(g[list(METRICS)].std(ddof=0).add_suffix('_SD')).reset_index()

def load_n(source,results):
    if source=='reference':
        d=pd.read_csv(ROOT/'reference/summary.csv')
    else:
        files=list(results.glob('fapi/n*/*/summary.csv'))+list(results.glob('fft/n*/*/summary.csv'))
        if not files:raise FileNotFoundError('No FA-PI/FFT summary.csv under results/paper')
        d=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
        if d.Smoke_Test.astype(str).str.lower().eq('true').any():raise ValueError('Smoke-test output is not paper data')
    d=d[d.Model.isin(['FA-PI-Softmax','FFT-Softmax','Smoothed-FFT-Softmax'])]
    if d.duplicated(['Model','N','Test_Condition']).any():raise ValueError('Duplicate results')
    return d

def load_bandwidth(source,results):
    if source=='reference':return pd.read_csv(ROOT/'reference/bandwidth_sensitivity_n500.csv')
    files=[results/'fapi_bandwidth/n0500'/c/f'sigma_{s:g}.csv' for c in CONDS for s in SIGMAS]
    missing=[f for f in files if not f.exists()]
    if missing:raise FileNotFoundError(f'{len(missing)} bandwidth units missing, e.g. {missing[0]}')
    return pd.concat([pd.read_csv(f) for f in files],ignore_index=True)

# ---------- tables ----------
def complete(s):
    s=s[s.Model.isin(MODELS)]
    got=set(zip(s.Model,s.Test_Condition))
    if not all((m,c) in got for m in MODELS for c in CONDS):raise ValueError('Need all four methods x 13 conditions at N=500')
    return s

def tables(s,out):
    for i,(k,name) in enumerate(METRICS.items(),start=1):
        v=s.assign(v=s[f'{k}_Mean'].map('{:.1f}'.format)+' ± '+s[f'{k}_SD'].map('{:.1f}'.format))
        t=v.pivot(index='Test_Condition',columns='Model',values='v').loc[CONDS,list(MODELS)]
        t.columns=list(MODELS.values());t.index=[LABEL[c] for c in CONDS]
        t.to_csv(out/f'tableS{i}_{name}_bridge_deck.csv',index_label='Condition')
    rows=[]
    for b,cs in BLOCKS.items():
        for m,lab in MODELS.items():
            sub=s[s.Model.eq(m)&s.Test_Condition.isin(cs)]
            rows.append({'Block':b,'Method':PAPER_NAME[lab],**{name:sub[f'{k}_Mean'].mean() for k,name in METRICS.items()}})
    pd.DataFrame(rows).round(1).to_csv(out/'table4_bridge_deck_binary.csv',index=False)

def n_table(d,out):
    rows=[]
    for m in ['FA-PI-Softmax','FFT-Softmax','Smoothed-FFT-Softmax']:
        for n in NS:
            sub=d[d.Model.eq(m)&d.N.eq(n)]
            if sorted(sub.Test_Condition)!=sorted(CONDS):raise ValueError(f'Table 5 needs all 13 conditions: {m}, N={n}')
            rows.append(dict(N=n,Method=MODELS[m],Mean_Accuracy=sub.Accuracy.mean()))  # equal-weight mean of 13 fold means
    t=pd.DataFrame(rows).pivot(index='N',columns='Method',values='Mean_Accuracy')[['FA-PI','FFT','Smoothed FFT']]
    t.round(2).to_csv(out/'table5_n_sensitivity_dorafshan.csv')
    return t

# ---------- figures (manuscript styles) ----------
def figure4(s,out,font):
    plt.rcParams.update(RC)
    fig,axs=plt.subplots(1,3,figsize=(13.5,4.3),sharey=True)
    fig.subplots_adjust(left=.07,right=.99,bottom=.16,top=.76,wspace=.13)
    for ax,(noise,title) in zip(axs,(('Gaussian','Gaussian noise'),('Harmonic','Sinusoidal interference'),('Harmonic_Gaussian','Mixed noise'))):
        conds=['Clean']+[f'{noise}_{x}dB' for x in (20,10,5,0)]
        for m in ('FFT-Softmax','Smoothed-FFT-Softmax','CWT-Softmax-Magnitude','FA-PI-Softmax'):
            lab=MODELS[m];sub=s[s.Model.eq(m)].set_index('Test_Condition').loc[conds]
            x=np.arange(5)+(-.04 if lab=='FFT' else .04 if lab=='Smoothed FFT' else 0.)
            ax.errorbar(x,sub.Accuracy_Mean,yerr=sub.Accuracy_SD,label='FA-PI (ours)' if lab=='FA-PI' else lab,**style(lab),
                elinewidth=.95,capsize=2.6,capthick=.95,zorder=4 if lab=='FA-PI' else 3)
        ax.set_title(title,fontsize=font+5,fontweight='bold',pad=10)
        ax.set_xticks(range(5),['Original','20','10','5','0']);ax.tick_params(labelsize=font-1)
        ax.set_ylim(70,100);ax.set_yticks(np.arange(70,101,5));ax.grid(alpha=.25,linewidth=.7);ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False);ax.set_xlabel('Condition / SNR (dB)',fontsize=font+3)
    axs[0].set_ylabel('Test accuracy (%)',fontsize=font+3)
    h,l=axs[0].get_legend_handles_labels();mp=dict(zip(l,h));order=['FA-PI (ours)','FFT','Smoothed FFT','CWT']
    fig.legend([mp[k] for k in order],order,loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.5,1.0),fontsize=font+3,handlelength=2.8)
    for ext in ('pdf','png'):fig.savefig(out/f'figure4_dorafshan.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

def figure5(b,refs,out,font):
    per_condition=b.groupby(['Sigma','Test_Condition']).Test_Acc.agg(['mean','size'])
    if not per_condition['size'].eq(5).all() or not per_condition.groupby('Sigma').size().eq(13).all():raise ValueError('Figure 5 needs 6 sigmas x 13 conditions x 5 folds')
    v=per_condition['mean'].groupby('Sigma').mean().reindex(SIGMAS)
    v.rename('Mean_Accuracy').to_csv(out/'figure5_bandwidth_dorafshan_values.csv')
    plt.rcParams.update(RC)
    fig,ax=plt.subplots(figsize=(5.9,4.3))
    ax.plot(SIGMAS,v.values,label='FA-PI',**style('FA-PI'))
    for sigma,value in zip(SIGMAS,v.values):
        ax.annotate(f'{value:.2f}',(sigma,value),xytext=(0,9),textcoords='offset points',ha='center',va='bottom',fontsize=font-.5)
    if refs is not None:
        for i,m in enumerate(('FFT','Smoothed FFT')):
            ax.axhline(refs[m],color=STYLES[m]['color'],linestyle=STYLES[m]['linestyle'],linewidth=1.8,label=m)
            ax.text(.035,.08-.055*i,f'{m} reference: {refs[m]:.2f}%',transform=ax.transAxes,fontsize=font-.5,color=STYLES[m]['color'],va='center')
    ax.spines[['top','right']].set_visible(False);ax.tick_params(labelsize=font+1);ax.grid(axis='y',color='#E4E7EB',linewidth=.65);ax.set_axisbelow(True)
    ax.set_xscale('log');ax.set_xticks(SIGMAS,[f'{s:g}' for s in SIGMAS]);ax.minorticks_off();ax.set_xlim(SIGMAS[0]/1.6,SIGMAS[-1]*1.6)
    ax.set_ylim(80,96);ax.set_yticks([80,84,88,92,96]);ax.set_xlabel('Gaussian kernel width, σ',fontsize=font+3);ax.set_ylabel('Mean test accuracy (%)',fontsize=font+4)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.17),ncol=3,frameon=False,fontsize=font+2,handlelength=3)
    for ext in ('pdf','png'):fig.savefig(out/f'figure5_bandwidth_dorafshan.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    return v

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source',choices=['reference','results'],default='reference')
    p.add_argument('--results-dir',type=Path,default=ROOT/'results/paper')
    p.add_argument('--output',type=Path)
    p.add_argument('--font-size',type=float,default=11)
    a=p.parse_args()
    out=a.output or ROOT/'paper_outputs'/a.source;out.mkdir(parents=True,exist_ok=True)
    refs=None
    def item(name,fn):
        try:fn();print('built  ',name)
        except (FileNotFoundError,ValueError) as e:print('SKIPPED',name,'--',e)
    def main_items():
        s=complete(load_metrics(a.source,a.results_dir));tables(s,out);figure4(s,out,a.font_size)
    def n_item():
        nonlocal refs
        t=n_table(load_n(a.source,a.results_dir),out);refs={m:t.loc[500,m] for m in ('FFT','Smoothed FFT')}
    item('Table 4, Tables S1-S4, Figure 4',main_items)
    item('Table 5',n_item)
    item('Figure 5'+('' if refs else ' (without FFT reference lines: Table 5 incomplete)'),lambda:figure5(load_bandwidth(a.source,a.results_dir),refs,out,a.font_size))
    print('Output:',out)
if __name__=='__main__':main()
