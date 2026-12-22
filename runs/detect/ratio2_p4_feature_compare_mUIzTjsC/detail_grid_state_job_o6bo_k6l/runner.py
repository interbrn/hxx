import os,json,subprocess
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
job=Path('/home/huangxinxin/undergraduate-github/runs/detect/ratio2_p4_feature_compare_mUIzTjsC/detail_grid_state_job_o6bo_k6l')
stamp=lambda:datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
env={**os.environ,"PYTHONPATH":'/home/huangxinxin/undergraduate-github',"OPENBLAS_NUM_THREADS":"2","OMP_NUM_THREADS":"2"}
with (job/"run.log").open("w") as log:
 child=subprocess.Popen(['/home/huangxinxin/undergraduate/.venv/bin/python', '-u', '/home/huangxinxin/undergraduate-github/runs/detect/ratio2_p4_feature_compare_mUIzTjsC/separate_detail_grid_state.py', '--gpu', '0', '--allow-shared-gpu', '--batch', '8'],cwd='/home/huangxinxin/undergraduate-github',stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env)
 (job/"status.json").write_text(json.dumps({"state":"running","pid":child.pid,"started":stamp(),"args":['/home/huangxinxin/undergraduate/.venv/bin/python', '-u', '/home/huangxinxin/undergraduate-github/runs/detect/ratio2_p4_feature_compare_mUIzTjsC/separate_detail_grid_state.py', '--gpu', '0', '--allow-shared-gpu', '--batch', '8']},ensure_ascii=False))
 code=child.wait()
 state=json.loads((job/"status.json").read_text())
 state.update(state="completed" if code==0 else "failed",returncode=code,finished=stamp())
 (job/"status.json").write_text(json.dumps(state,ensure_ascii=False,indent=2))
