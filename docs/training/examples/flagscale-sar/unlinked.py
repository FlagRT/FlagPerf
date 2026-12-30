# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
import json,sys,csv
from collections import Counter,defaultdict
from pathlib import Path
root=Path(sys.argv[1]);tags=sys.argv[2:];names=Counter();count=Counter();why=Counter();total=0
for tag in tags:
    p=root/(tag+'-prof')/'capture/rank-0';sm=json.loads((p/'summary.json').read_text());n=0
    for f in sorted(p.glob('window-*/trace.json'),key=lambda f:int(f.parent.name.split('-')[1])):
        events=json.loads(f.read_text(encoding='utf8'))['traceEvents'];links=defaultdict(set);cpu=set()
        for e in events:
            if e.get('ph')!='X':continue
            a=e.get('args',{});x=a.get('External id');cat=e.get('cat','')
            if x is not None:
                if cat=='cpu_op':cpu.add(x)
                elif cat.endswith(('_runtime','_driver')) and 'correlation' in a:links[a['correlation']].add(x)
        for e in events:
            if e.get('ph')!='X' or e.get('cat') not in ('kernel','gpu_memcpy','gpu_memset'):continue
            a=e['args'];l=set(links[a.get('correlation')]);x=a.get('External id');t=round(e['dur']*1000);total+=t
            if x is not None:l.add(x)
            if len(l)==1 and l<=cpu:continue
            n+=1;k=e['name'];names[k]+=t;count[k]+=1;why['no_link' if not l else 'multiple' if len(l)>1 else 'not_cpu_op']+=1
    print(tag,n,sm['unattributed_events'])
    assert n==sm['unattributed_events']
print(why,[(k[:120],count[k],round(t/total*100,3)) for k,t in names.most_common(5)])
if len(tags)==3:
    with open('tables/DIN/unlinked.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['name','events','work_ns','pct_of_all_device_work']);w.writerows([k,count[k],v,100*v/total] for k,v in names.most_common())
