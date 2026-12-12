import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
OUT=Path('figures/bao-cao');OUT.mkdir(exist_ok=True)
def read(path):
    rows={}
    for r in csv.DictReader(open(path)):
        rows[int(r['global_step'])]=r
    return rows
segments=[('runs/2-4/hien-transfer-seed1-1m',1003520),('runs/2-4/hien-resume-seed1-3m',1503232),('runs/2-4/hien-resume-seed1-3m-part2',3002368)]
rows={}
for run,stop in segments: rows.update({k:v for k,v in read(run+'/progress.csv').items() if k<=stop})
metrics=[('ep_return','Lợi tức train'),('x_pos','Vị trí x'),('flag_rate','Tỉ lệ chạm cờ train'),('entropy','Entropy'),('approx_kl','Approx. KL'),('clipfrac','Clip fraction')]
fig,axes=plt.subplots(3,2,figsize=(7.3,7.4),layout='constrained')
for ax,(key,title) in zip(axes.flat,metrics):
    x=sorted(rows);y=[float(rows[k][key]) for k in x]
    if len(y)>20:
        y=[sum(y[max(0,i-9):i+1])/len(y[max(0,i-9):i+1]) for i in range(len(y))]
    ax.plot([k/1e6 for k in x],y,color='#147d92',lw=1.3)
    ax.axvline(1.00352,color='#b56a17',ls='--',lw=.9);ax.axvline(1.503232,color='#8a8c91',ls=':',lw=.9)
    ax.set(title=title,xlabel='Triệu bước');ax.grid(alpha=.18)
fig.savefig(OUT/'2-4-duong-cong.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(7.3,4.5),layout='constrained')
for run,label,color in [('runs/1-4/cuc-chuyen-giao-g099-seed1-2m','Chuyển giao','#147d92'),('runs/1-4/cuc-tu-dau-g099-seed1-2m','Từ đầu','#b56a17')]:
    data=read(run+'/progress.csv');x=sorted(data)
    for ax,(key,title) in zip(axes.flat,[metrics[0],metrics[2],metrics[3],metrics[4]]):
        y=[float(data[k][key]) for k in x]
        y=[sum(y[max(0,i-9):i+1])/len(y[max(0,i-9):i+1]) for i in range(len(y))]
        ax.plot([k/1e6 for k in x],y,label=label,color=color,lw=1)
        ax.set(title=title,xlabel='Triệu bước');ax.grid(alpha=.18)
axes[0,0].legend(fontsize=8)
fig.savefig(OUT/'chuyen-giao-2m.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(2,1,figsize=(7.3,4.5),layout='constrained')
for p,label,c in [('best_models/1-4/evaluation_100.json','Baseline 1M','#b56a17'),('runs/1-4/chi/evaluation_100.json','Chi shaping 3M','#147d92')]:
    j=json.load(open(p));axes[0].hist(j['x_pos'],bins=[1200,1400,1600,1800,2000,2200,2240,2280],alpha=.65,label=label,color=c)
axes[0].set(title='1-4: vị trí kết thúc, 100 lượt seed 2026',xlabel='x cuối lượt',ylabel='Số lượt');axes[0].legend(fontsize=8)
j=json.load(open('runs/4-2/chi/evaluation_100.json'))
axes[1].hist(j['x_pos'],bins=range(0,3801,200),color='#147d92')
axes[1].axvline(3161,color='#b56a17',ls='--',label='Cờ khoảng x=3161');axes[1].axvspan(3500,3600,color='#b56a17',alpha=.25,label='Warp zone')
axes[1].set(title='4-2: vị trí kết thúc, 100 lượt seed 2026',xlabel='x cuối lượt',ylabel='Số lượt');axes[1].legend(fontsize=8)
fig.savefig(OUT/'vi-tri-ket-thuc.png',dpi=180);plt.close(fig)
print('Generated 3 report figures')