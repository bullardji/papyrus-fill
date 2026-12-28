"""Separate development sites for method design, outside the comparison windings."""
from pathlib import Path

import numpy as np
import torch
from fixtures import V139, mesh, store
from surfnet.common import tifxyz
from surfnet.data.sheet import CELL_UM
from surfnet.eval.cases import layout, place_blocks
from surfnet.infer.correct import _to_model_grid
from surfnet.infer.surface import normals


def build(data):
    rng=np.random.default_rng(1234)
    for winding,prefix in [(31,"20260130000000-w031_2026013019"),(37,"20260310000000-w037_2026031015")]:
        url=f"PHerc0139/segments/{prefix}/mesh/{prefix[:14]}-on-20250728140407-9.362um-t2.tifxyz"
        path=data/"mesh"/prefix
        mesh(url,path)
        p,v,_=tifxyz.read(path)
        p,v,_,_=_to_model_grid(p,v,{},CELL_UM/9.362)
        n=normals(torch.as_tensor(p),torch.as_tensor(v),None).numpy()
        for i,(r,c) in enumerate(place_blocks(v,290,3,rng)):
            for size in (80,160,250):
                case=dict(kind="fill",size=size,layout="ring",known=20)
                w=size+40
                dr=r+(290-w)//2
                dc=c+(290-w)//2
                sl=np.s_[dr:dr+w,dc:dc+w]
                k,s=layout(w,case,rng)
                z=dict(P=p[sl].astype('f4'),N=n[sl].astype('f4'),V=v[sl],K=k,S=s)
                info=dict(name=f"dev{winding}_{i}_{size:03d}",location=i,case=case,pitch_um=9.362,spacing_vox=13.0,origin=[dr,dc],mesh=url)
                store(data/"dev",info,z,V139)
if __name__=='__main__':
    import sys
    build(Path(sys.argv[1]))
