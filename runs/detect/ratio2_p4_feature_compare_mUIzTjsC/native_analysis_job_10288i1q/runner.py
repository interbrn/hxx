from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,subprocess,os
p=Path(__file__).parent
args=['/home/huangxinxin/undergraduate/.venv/bin/python','-u','/home/huangxinxin/undergraduate-github/runs/detect/ratio2_p4_feature_compare_mUIzTjsC/analyze_native_layers.py','/home/huangxinxin/undergraduate-github/runs/detect/ratio2_p4_feature_compare_mUIzTjsC/native_profile__ut0brnd','--neighbor-control']
env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
with (p/'run.log').open('w') as f:
 child=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT,env=env,cwd='/home/huangxinxin/undergraduate-github')
 state=dict(state='running',pid=child.pid,started=now(),args=args)
 (p/'status.json').write_text(json.dumps(state))
 result=child.wait();state.update(state='completed' if result==0 else 'failed',returncode=result,finished=now())
 (p/'status.json').write_text(json.dumps(state))
