# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
import sys, os, time, json, torch
from pathlib import Path
from omegaconf import OmegaConf as O
from flagprof.training import profile, schedule
from flagprof.training.profile_report import group_report
if not __debug__: raise SystemExit('Do not use python -O')
module, vendor, tag = sys.argv[1:4]
name = {'ads':'din_ml20m','rec':'lightgcn'}[module]
root = Path('results') / tag
root.mkdir(parents=True, exist_ok=False)
for k in ('ADS','REC'):
    os.environ['FLAGOS_'+k+'_DATA'] = str(Path('data').resolve())
    os.environ['FLAGOS_'+k+'_CKPTS'] = str(root.resolve())
os.environ['FLAGSCALE_DEVICE']='cuda'
assert torch.cuda.device_count()==1
assert {'thead':'ZW810E','nvidia':'A100'}[vendor] in torch.cuda.get_device_name(0)
assert tag.endswith(('-base','-prof'))
print('ENV',torch.__version__,torch.cuda.get_device_properties(0),flush=True)
cfg=O.load(f'examples/{module}/conf/train.yaml')
cfg.train=O.merge(cfg.train,O.load(f'examples/{module}/conf/train/{name}.yaml'))
O.resolve(cfg)
O.save(cfg,root/'config.yaml')
path=Path(f'flagscale/train/train_{module}.py')
code=path.read_text()
anchor='\n        steps += 1\n'
assert code.count(anchor)==1
class Finished(BaseException): pass
losses=[]
clock=[]
mode=tag.split('-')[-1]
# Zero based: three independent six-update windows, two SDK warmups per window.
plan=schedule(16,70,2,6,24)
prof=profile(out=str(root/'capture'),vendor=vendor,group_id=tag,schedule=plan,enabled=mode!='base')
def step(loss):
    losses.append(loss.detach())
    n=len(losses)
    if n==10 or n==70:
        torch.cuda.synchronize()
        clock.append(time.perf_counter())
    if os.getenv('P0_BOUNDARY_CHECK')=='1' and mode=='prof' and n in (16,40,64):
        torch.cuda.synchronize()  # Separate diagnostic; never used by the baseline.
    prof.step()
    if n==70: raise Finished
ns={'__name__':'p0_train_'+module,'__file__':str(path.resolve()),'profile_tick':step}
exec(compile(code.replace(anchor,anchor+'        profile_tick(loss)\n'),str(path),'exec'),ns)
with prof:
    try: ns['train'](cfg)
    except Finished: pass
assert len(losses)==70
values=torch.stack(losses).float().cpu().tolist()
info=dict(model=name,device=torch.cuda.get_device_name(0),torch=str(torch.__version__),loss=values,elapsed_60=clock[1]-clock[0],peak_allocated=torch.cuda.max_memory_allocated())
(root/'run.json').write_text(json.dumps(info,allow_nan=False,indent=2))
if mode!='base': group_report(root/'capture')
print('DONE',tag,values[-1],info['elapsed_60'],flush=True)
