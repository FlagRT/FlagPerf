# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
import json,csv,statistics as st,math,sys,hashlib,shutil
from collections import Counter,defaultdict
from pathlib import Path
import yaml
if not __debug__: raise SystemExit('Do not disable evidence checks with -O')

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def check(root,out,tags):
    assert len(tags)==len(set(tags))==3, 'expected three different pairs'
    out.mkdir(exist_ok=True,parents=True)
    steps=[]; losses=[]; runs=[]; agg=defaultdict(Counter); kernels=defaultdict(Counter); parts=[]; profiles=[]; ref=None
    for tag in tags:
        pr=root/(tag+'-prof'); base=root/(tag+'-base'); cap=pr/'capture'; rank=cap/'rank-0'
        a,b=[read(p/'run.json') for p in (pr,base)]
        for p in (pr,base):
            cfg=yaml.safe_load((p/'config.yaml').read_text(encoding='utf8'))['train']; cfg.pop('system'); cfg.pop('output_dir')
            if ref is None: ref=cfg
            assert cfg==ref and cfg['model']['torch_dtype']=='fp32' and cfg['seed']==42 and cfg['data'].get('max_samples') is None
        assert a['device']==b['device'] and len(a['loss'])==len(b['loss'])==70
        assert all(math.isfinite(z) for z in a['loss']+b['loss'])
        delta=[abs(x-y) for x,y in zip(a['loss'],b['loss'])]
        losses.extend(dict(run=tag,step=i,profile_loss=x,base_loss=y,abs_diff=delta[i]) for i,(x,y) in enumerate(zip(a['loss'],b['loss'])))
        m=read(rank/'manifest.json'); s=read(rank/'summary.json');ops=read(rank/'operators.json')
        assert m['group_id']==tag+'-prof' and m['rank']==0 and len(s['coverage'])==3
        assert m['schedule']==dict(start=16,stop=70,warmup=2,active=6,period=24)
        assert a['model']==b['model']==cfg['name'] and a['torch']==b['torch']
        assert m['state']==s['state']=='complete' and m['world_size']==1 and m['next_step']==70
        assert [w['start'] for w in m['windows']]==[16,40,64] and all(w['state']=='complete' for w in m['windows'])
        assert [x['step'] for x in s['steps']]==[i+j for i in [16,40,64] for j in range(6)] and all(x['status']=='ok' for x in s['steps'])
        assert sum(x['device_events'] for x in ops)==s['device_events']>0
        assert all(not any(c[k] for k in ('unverified_device_events','duplicate_device_events','excluded_partial_events')) for c in s['coverage'])
        steps.extend(dict(run=tag,**x) for x in s['steps'])
        total=sum(x['device_work_ns'] or 0 for x in ops); raw_ns=raw_n=kn=0
        for w,c in zip(m['windows'],s['coverage']):
            tr=read(rank/w['trace'])['traceEvents']; w_ns=0; nk=0; ms=[]
            for e in tr:
                if e.get('ph')!='X':continue
                cat=e.get('cat'); name=e['name']
                if cat in ['user_annotation','cpu_op'] and name.startswith('flagprof.update/'):ms.append(int(name.split('/')[-1]))
                if cat not in ['kernel','gpu_memcpy','gpu_memset']:continue
                assert str(e['args']['device'])==str(m['device']); t=round(e['dur']*1000); w_ns+=t;raw_n+=1
                if cat=='kernel':nk+=1
                kernels[cat,name].update(events=1,work_ns=t,bytes_reported=e['args'].get('bytes',0))
            assert sorted(ms)==w['steps'] and nk>0
            raw_ns+=w_ns;kn+=nk
            parts.append(dict(run=tag,start=w['start'],kernels=nk,work_ms=w_ns/1e6,outside_ms=c['outside_device_work_ns']/1e6))
        assert raw_n==s['device_events'] and abs(raw_ns-total)<=raw_n*3,(raw_n,s['device_events'],raw_ns,total)
        for x in ops:
            acc=agg[x['name']];acc.update({k:x[k] or 0 for k in ['calls','cpu_self_ns','cpu_total_ns','device_events','device_work_ns']});acc[tag]=x['device_pct'] or 0
        wall=b['elapsed_60']/60; prof=a['elapsed_60']/60
        runs.append(dict(run=tag,device=a['device'],batch=cfg['batch_size'],base_ms=wall*1000,examples_s=cfg['batch_size']/wall,profile_ms=prof*1000,profile_change_pct=(prof/wall-1)*100,peak_base_MiB=b['peak_allocated']/2**20,peak_prof_MiB=a['peak_allocated']/2**20,first_loss=b['loss'][0],last_loss=b['loss'][-1],max_diff=max(delta),events=raw_n,kernels=kn,unattributed=s['unattributed_events'],work_ms=total/1e6,status=s['device_status']))
    if any(r['max_diff'] for r in runs):
        print('WARNING: loss differs; review loss.csv before accepting this run')
    n=len(steps); dt=sum(x['device_work_ns'] for x in agg.values()); ct=sum(x['cpu_self_ns'] for x in agg.values());rows=[]
    for k,v in sorted(agg.items(),key=lambda kv:-kv[1]['device_work_ns']):
        rows.append(dict(name=k,calls=v['calls'],calls_step=v['calls']/n,cpu_self_ms=v['cpu_self_ns']/1e6,cpu_total_ms=v['cpu_total_ns']/1e6,cpu_pct=100*v['cpu_self_ns']/ct,device_events=v['device_events'],device_ms=v['device_work_ns']/1e6,device_ms_step=v['device_work_ns']/1e6/n,device_pct=100*v['device_work_ns']/dt,**{t+'_pct':v[t] for t in tags}))
    kr=[dict(category=c,name=k,**v,ms_step=v['work_ns']/1e6/n,pct=100*v['work_ns']/dt) for (c,k),v in sorted(kernels.items(),key=lambda kv:-kv[1]['work_ns'])]
    for file,data in [('operators',rows),('cpu',sorted(rows,key=lambda r:-r['cpu_self_ms'])),('kernels',kr),('runs',runs),('steps',steps),('loss',losses),('windows',parts)]:save(out/(file+'.csv'),data)
    print(out,[(x['run'],round(x['base_ms'],3),x['kernels'],x['max_diff']) for x in runs]);print([(x['name'],round(x['device_pct'],2)) for x in rows[:9]]);print([(x['name'][:56],round(x['pct'],2)) for x in kr[:7]])
if __name__=='__main__':check(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])
