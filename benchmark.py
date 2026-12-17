"""Run paired baseline/reflex experiments in separate native processes.
No packages installed; every run bounded by steps and wall-clock timeout.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path
from itertools import product
import numpy as np
from scenarios import SCENARIOS

def validate(data,steps):
    if data.get('status')!='step_limit': return 'incomplete'
    items=data.get('instances',[])
    if len(items)!=1 or items[0].get('control_steps')!=steps: return 'incomplete'
    if items[0].get('spawn_fallback'): return 'spawn_fallback'
    if not items[0].get('initial_robot'): return 'missing_initial_state'
    return 'complete'

def compare(a,b):
    if a['status']!='complete' or b['status']!='complete': return {'status':'not_comparable'}
    a,b=a['metrics'],b['metrics']; x,y=a['initial_robot'],b['initial_robot']
    same=all(np.allclose(x[k],y[k],atol=1e-5,rtol=0) for k in ('root_qpos','root_qvel','joint_pos','joint_vel')) and np.allclose(a['initial_player'],b['initial_player'],atol=1e-5,rtol=0)
    return dict(status='initial_states_match' if same else 'initial_states_differ',baseline_contact=a['first_player_contact_step'],reflex_contact=b['first_player_contact_step'],baseline_min_height=a['min_root_height'],reflex_min_height=b['min_root_height'],baseline_reset_count=a['reset_count'],reflex_reset_count=b['reset_count'],baseline_down_frames=a['down_frames'],reflex_down_frames=b['down_frames'],reflex_active_frames=b['reflex_frames'],reflex_first_brace=b['first_brace_step'])

def main():
    p=argparse.ArgumentParser(); p.add_argument('--repo',default=r'E:\training_resources\repos\ProtoMotions'); p.add_argument('--out',type=Path,default=Path(__file__).parent / 'benchmarks'); p.add_argument('--steps',type=int,default=180); p.add_argument('--timeout',type=int,default=300); p.add_argument('--seeds',nargs='+',type=int,default=[42]); p.add_argument('--scenarios',nargs='+',choices=SCENARIOS[2:],default=['front','rear','left','right','near_miss','recede','idle']); p.add_argument('--continue-on-error',action='store_true'); args=p.parse_args()
    if args.steps<1 or args.timeout<1: p.error('steps/timeout must be positive')
    out=args.out.resolve()/time.strftime('%Y%m%d-%H%M%S'); out.mkdir(parents=True); report=dict(steps=args.steps,runs=[],pairs=[])
    def save(): (out/'benchmark_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    for case,seed in product(args.scenarios,args.seeds):
        pair=[]
        for reflex in (False,True):
            label=f'{case}_{seed}_{"reflex" if reflex else "baseline"}'; folder=out/label; folder.mkdir(); cmd=[sys.executable,str(Path(__file__).with_name('run_m05.py')),'--repo',args.repo,'--out',str(folder),'--scenario',case,'--seed',str(seed),'--steps',str(args.steps),'--headless','--reflex' if reflex else '--no-reflex']
            print('[BENCHMARK]',label,flush=True); entry=dict(case=case,seed=seed,reflex=reflex,status='incomplete',folder=str(folder))
            try:
                with (folder/'console.txt').open('w',encoding='utf8') as log: r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=args.timeout)
                entry['returncode']=r.returncode
                summaries=list(folder.glob('*/summary.json'))
                if len(summaries)==1:
                    data=json.loads(summaries[0].read_text(encoding='utf8')); entry['status']=validate(data,args.steps) if r.returncode==0 else 'runtime_error'; entry['metrics']=data['instances'][0] if data.get('instances') else {}
                elif r.returncode!=0: entry['status']='runtime_error'
            except subprocess.TimeoutExpired: entry['status']='timeout'
            except (OSError,ValueError,KeyError) as exc: entry['status']='runner_error'; entry['error']=str(exc)
            report['runs'].append(entry); pair.append(entry); save(); print('  ',entry['status'],flush=True)
            if entry['status'] not in ('complete','spawn_fallback') and not args.continue_on_error:
                print('Stopped after failed run. Read',folder/'console.txt',flush=True); return 1
        report['pairs'].append(dict(case=case,seed=seed,**compare(*pair))); save()
    print('Report:',out/'benchmark_report.json'); return 0
if __name__=='__main__': sys.exit(main())
