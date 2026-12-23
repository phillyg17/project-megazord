"""Plot discovery results separately from reserved IFBench performance."""
import csv,json,os,tempfile
from pathlib import Path
from gate_data import REPORT
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'megazord-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

def rows(file):
    with (REPORT/file).open() as f: return list(csv.DictReader(f))

def main():
    raw=json.loads((REPORT/'transfers.json').read_text())
    variants=raw['interventions']
    names=['Gemma-IT control','Attention','MLP','7 global blocks','35 sliding blocks',
           'Layers 0–13','Layers 14–27','Layers 28–41','Rank 8','Rank 16','Layers 14–20','Layers 21–27']
    keys=['rebatched','attention','mlp','global','sliding','early','middle','late','rank8','rank16',
          'middle-14-15-16-17-18-19-20','middle-21-22-23-24-25-26-27']
    hits=[sum(variants['screen-'+k]['correct'].values()) for k in keys]
    assert hits[6]==max(hits)
    base=[r for r in rows('IFBench.csv') if r['split']=='confirmation']
    edit=[r for r in rows('winner.csv') if r['split']=='confirmation']
    assert len(base)==len(edit)==100
    vals=[sum(int(r[k]) for r in table) for k,table in
          [('it_prompt_loose',base),('screen-middle',edit),('bolt_prompt_loose',base)]]
    navy='#122f48'
    teal='#007866'
    blue='#3e60af'
    gray='#536d80'
    rule='#dbe5eb'
    fig=plt.figure(figsize=(12.6,6.6),facecolor='white')
    fig.text(.036,.935,'MEGAZORD     /     03      +      IFBENCH     ·     THINKING ENABLED',size=10,color=teal,weight='bold')
    fig.text(.036,.859,'The middle 14 layers improved instruction following',size=21,color=navy,weight='bold')
    fig.text(.036,.77,'Selecting the transfer',size=14,weight='bold',color=navy)
    fig.text(.036,.722,'Correct answers on 129 selected discovery prompts',size=10,color=gray)
    ax=fig.add_axes([.181,.123,.315,.562])
    ax.set_ylim(11.7,-.7)
    ax.set_xlim(60,116)
    ax.set_yticks(range(12),names)
    ax.set_xticks([60,70,80,90,100,110])
    ax.grid(axis='x',color=rule,lw=.7)
    ax.axvline(hits[0],color=gray,ls='--',lw=1)
    ax.tick_params(length=0,colors=gray,labelsize=10,pad=6)
    ax.spines[:].set_visible(False)
    ax.axhspan(5.52,6.48,color=teal,alpha=.08)
    ax.axhline(9.5,color=rule,lw=1)
    for i,count in enumerate(hits):
        color=teal if i==6 else blue if i>=10 else gray
        ax.plot(count,i,'o',color=color,ms=8 if i==6 else 6)
        ax.text(count+1.7,i,str(count),color=color,weight='bold',va='center',fontsize=10)
        ax.get_yticklabels()[i].set_color(color)
    ax.get_yticklabels()[6].set_weight('bold')
    fig.add_artist(plt.Line2D([.527,.527],[.11,.798],color=rule))
    fig.text(.56,.77,'Checking the selected layers',size=14,weight='bold',color=navy)
    fig.text(.56,.722,'Correct answers on 100 prompts reserved before testing',size=10,color=gray)
    ax2=fig.add_axes([.56,.323,.382,.347])
    ax2.set_xlim(0,100)
    ax2.set_ylim(2.5,-.56)
    ax2.axis('off')
    for i,(label,count,color) in enumerate(zip(['Gemma-IT','Gemma-IT with Bolt layers 14–27','Full Bolt'],vals,[gray,teal,blue])):
        ax2.text(0,i-.13,label,fontsize=11,color=color,weight='bold',va='center')
        ax2.text(100,i-.13,f'{count}%',fontsize=12,color=color,weight='bold',ha='right',va='center')
        ax2.barh(i+.24,100,.22,color='#e8eef2')
        ax2.barh(i+.24,count,.22,color=color)
    p=raw['evaluation']['confirmation']['paired']
    fig.text(.56,.245,f"+{p['net']} percentage points",size=17,color=teal,weight='bold')
    fig.text(.56,.183,f"{p['wins']} wins and {p['losses']} loss against Gemma-IT on reserved prompts.",size=11,color=navy)
    fig.text(.56,.127,'The two seven-layer groups each trailed the full transfer.',size=10,color=gray)
    fig.text(.036,.026,'IFBench loose prompt accuracy. The discovery set favors cases where the original models disagreed. The two panels use different prompts.',size=9,color=gray)
    fig.savefig(REPORT/'transfer.png',dpi=140)
    plt.close(fig)

if __name__=='__main__': main()
