"""Offline contact diagnostics even for cases that did not reach a physics rollout."""
import json
from pathlib import Path

import numpy as np


def export(out, scene, report, audit, ranked, summary):
    raw = {link: [[p['point_index'],p['position_part_m']] for p in item['greedy']['points']]
           for link,item in report['parts'].items()}
    scale = scene['source_to_target_scale']
    meshes = {link:{k:geo[k] for k in ('vertices_m','faces')} for link,geo in scene['links'].items()}
    rows = []
    for index,(i,trial) in enumerate(ranked):
        row = audit[i]
        contacts = []
        for role,prior,site in zip(row['transferred']['tool_roles'],row['transferred']['anchors'],
                                   trial['contacts'],strict=True):
            point=prior['model_contact']
            contacts.append(dict(role=role, link=site['link'], index=point['point_index'],
                raw=np.multiply(point['position_part_m'],scale).tolist(), source=prior['position_local_m'],
                source_index=prior['point_index'], final=site['position_local_m'], final_index=site['point_index'],
                cad=site.get('opposite_pad_local_m')))
        rows.append(dict(id=index, prior=i, fallback=row['used_unrefined_source'], contacts=contacts,
                         rho=trial['rho'], passed=trial['passes']))
    desk=scene.get('task')=='assembly'
    phases=[]
    for f in scene['keyframes']:
        if desk:
            poses=f['world_from_link']
            phases.append(dict(name=f['name'],pose=np.linalg.solve(poses['top'],poses['leg']),angle=None))
        else:
            phases.append(dict(name=f['name'],pose=f['base_from_lid'],angle=float(np.degrees(f['hinge_rad']))))
    data=dict(profile=out.name,mask=summary.get('mask'),meshes=meshes,phases=phases,rows=rows,
              selected=summary['selected_target'],status=summary['status'],executed=summary['motion_executed'],
              title=(scene['episode']+' / '+scene['assembly']['leg'] if desk else 'S2'),
              desk=desk,scale=scale,raw=raw)
    content=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'),
                       default=lambda a:a.tolist()).replace('</','<\\/')
    template=Path(__file__).with_suffix('.html').read_text()
    (out/'contacts.html').write_text(template.replace('__CONTACTS__',content))
