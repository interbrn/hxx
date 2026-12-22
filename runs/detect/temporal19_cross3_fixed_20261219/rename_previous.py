"""Rename completed misnamed runs to their audited actual layouts, preserving provenance."""
import csv
import json
import shutil
from pathlib import Path

REPO=Path('/home/huangxinxin/undergraduate-github').resolve()
BATCH=REPO/'runs/detect/temporal19_cross6_20261218'
DIAG=REPO/'runs/detect/temporal_cross6_diagnostics_20261219/summary'
mapping={'two':'two_three_repeat','two_five':'two_three_five','two_four':'two_three_four_repeat'}
audit={r['name']:r for r in json.loads((DIAG/'layout_audit.json').read_text())}
assert audit['two']['actual']==['p2','p3'] and audit['two_five']['actual']==['p2','p3','p5'] and audit['two_four']['actual']==['p2','p3','p4']


def read_table(path, delimiter=','):
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f,delimiter=delimiter);return list(reader),list(reader.fieldnames)


def write_table(path, rows, fields, delimiter=','):
    with path.open('w',encoding='utf-8-sig' if delimiter==',' else 'utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,delimiter=delimiter);writer.writeheader();writer.writerows(rows)


status,_=read_table(BATCH/'status.tsv','\t')
assert len(status)==6 and all(r['train_exit']=='0' and r['reval_exit']=='0' for r in status),status
renames=[]
for old,new in mapping.items():
    for parent,suffix in [(BATCH,''),(BATCH,'.log'),(BATCH/'coco_reval',''),(BATCH/'coco_reval','.log')]:
        source=parent/(old+suffix);target=parent/(new+suffix)
        assert source.exists() and not target.exists(),(source,target)
        assert source.resolve().is_relative_to(BATCH.resolve()) and target.resolve().is_relative_to(BATCH.resolve())
        renames.append((source,target))
backup=BATCH/'renaming_provenance'
backup.mkdir(exist_ok=False)
for name in ('comparison_11.csv','gpu_map.tsv','pids.tsv','status.tsv','summarize.py'):
    shutil.copy2(BATCH/name,backup/name)
for old in mapping:
    shutil.copy2(BATCH/'coco_reval'/old/'comparison.json',backup/f'{old}_comparison.json')

for source,target in renames:
    source.rename(target)

identity=[]
for old,r in audit.items():
    current=mapping.get(old,old)
    record={'original_name':old,'current_name':current,'requested_cross_layer_stages':r['requested'],'actual_cross_layer_stages':r['actual'],'sources':r['sources']}
    (BATCH/current/'layout_identity.json').write_text(json.dumps(record,indent=2)+'\n')
    identity.append(record)
    path=BATCH/'coco_reval'/current/'comparison.json'
    result=json.loads(path.read_text())
    result.update(original_group=result['group'],original_checkpoint=result['checkpoint'],group=current,checkpoint=str(BATCH/current/'weights/best.pt'),actual_cross_layer_stages=r['actual'])
    path.write_text(json.dumps(result,indent=2)+'\n')

for filename in ('status.tsv','pids.tsv','gpu_map.tsv'):
    path=BATCH/filename;rows,fields=read_table(path,'\t')
    for row in rows:
        old=row['group'];row['group']=mapping.get(old,old)
        if filename=='gpu_map.tsv':
            row['requested_cross_layer_stages']=row['cross_layer_stages'];row['cross_layer_stages']=','.join(audit[old]['actual'])
    if filename=='gpu_map.tsv':fields.append('requested_cross_layer_stages')
    write_table(path,rows,fields,'\t')

layouts={'temporal_ir':'IR only','temporal_rgb':'RGB only','temporal_feature_up':'same layer','temporal_cross_all':'p2,p3,p4,p5','temporal_input_up':'input upsampling'}
rows,fields=read_table(BATCH/'comparison_11.csv')
for row in rows:
    old=row['group'];row['original_group']=old;row['group']=mapping.get(old,old)
    row['actual_layout']=','.join(audit[old]['actual']) if old in audit else layouts[old]
write_table(BATCH/'comparison_11.csv',rows,fields+['actual_layout','original_group'])

# Keep the historical launch inputs/args and their names. Update the result
# reader so future summaries use the renamed directories.
summary=BATCH/'summarize.py'
source=summary.read_text()
old_names="new_names = ['two','three','two_three','two_three_four','two_five','two_four']"
new_names="new_names = ['two_three_repeat','three','two_three','two_three_four','two_three_five','two_three_four_repeat']"
assert old_names in source
source=source.replace(old_names,new_names)
source=source.replace("rows.append({'group': name,", "rows.append({'group': name, 'actual_layout': ','.join(data.get('actual_cross_layer_stages', [])) if base == BATCH else {str(old_names[0]):'IR only',str(old_names[1]):'RGB only',str(old_names[2]):'same layer',str(old_names[3]):'p2,p3,p4,p5',str(old_names[4]):'input upsampling'}[name], 'original_group': data.get('original_group', name),")
summary.write_text(source)
for path in (BATCH/'layout_names.json',DIAG/'layout_names.json'):
    path.write_text(json.dumps(identity,indent=2)+'\n')
print(json.dumps(identity,indent=2))
