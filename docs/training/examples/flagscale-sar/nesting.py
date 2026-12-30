# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
from pathlib import Path
from collections import Counter
import json,csv,sys
root=Path(sys.argv[1])
for model in sys.argv[2:]:
    parents=Counter()
    names={'aten::_coalesce','aten::addmm','aten::copy_','aten::mm','aten::mul','aten::native_batch_norm','aten::native_batch_norm_backward','aten::bmm','aten::embedding_dense_backward','aten::sum','aten::add','aten::div','aten::bernoulli_','aten::sigmoid'}
    p=Path('tables')/model
    for row in list(csv.DictReader((p/'runs.csv').open(encoding='utf-8-sig'))):
        for f in sorted((root/(row['run']+'-prof')/'capture/rank-0').glob('window-*/trace.json')):
            st={}
            for x in sorted((e for e in json.loads(f.read_text(encoding='utf-8'))['traceEvents'] if e.get('ph')=='X' and e.get('cat') in ('cpu_op','user_annotation')),key=lambda x:(x['ts'],-x['dur'])):
                q=st.setdefault((x['pid'],x['tid']),[])
                while q and q[-1][1]<x['ts']+x['dur']-.002:q.pop()
                if x['name'] in names:parents[x['name'],' > '.join(k for k,_ in q if not k.startswith(('flagprof.update','ProfilerStep'))) or '(root)']+=1
                q.append((x['name'],x['ts']+x['dur']))
    with (p/'parents.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['operator','enclosing_cpu_events','calls']);w.writerows((k,v,n) for (k,v),n in parents.most_common())
    print([(k,v[-125:],n) for (k,v),n in parents.most_common() if k in ('aten::_coalesce','aten::addmm','aten::mm','aten::native_batch_norm_backward')][:10])
