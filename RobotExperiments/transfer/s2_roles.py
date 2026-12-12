"""Contact eligibility for the two verified axis-aligned demo_share S2 CAD links."""
from itertools import product

import numpy as np


class S2Roles:
    """Derive rectangular handle envelopes from mesh planes, never choose a point."""
    tol = 1e-6

    def __init__(self, scene):
        self.handles = {}
        for link, axis, direction in [('base', 0, -1), ('lid', 2, 1)]:
            vertices = np.asarray(scene['links'][link]['vertices_m'])
            if link == 'base':
                self.floor_z = float(vertices[:, 2].min())
            # The outmost face spans the handle head. The adjacent plane is
            # the back of that head (base) or the top of the lid plate (lid).
            distance = direction * vertices[:, axis]
            end = distance.max()
            face = vertices[distance >= end - self.tol]
            inner = distance[distance < end - self.tol]
            if len(face) < 4 or not len(inner):
                raise ValueError(f'Cannot identify S2 rectangular {link} handle')
            lo, hi = face.min(0), face.max(0)
            lo[axis], hi[axis] = sorted((direction*end, direction*inner.max()))
            if np.any(hi-lo <= self.tol):
                raise ValueError(f'Degenerate S2 {link} handle')
            self.handles[link] = (lo, hi)

    def on_handle(self, link, xyz):
        lo, hi = self.handles[link]
        return bool(np.all((np.asarray(xyz) >= lo-self.tol) & (np.asarray(xyz) <= hi+self.tol)))

    def eligible(self, site):
        p = site['position_local_m']
        if site['kind'] == 'P':
            return (site['link'] == 'base' and abs(p[2]-self.floor_z) <= self.tol
                    and site['normal_local'][2] < -.999)
        return self.on_handle(site['link'], p)

    def tool_fits(self, site, settings):
        if not self.eligible(site):
            return False
        if site['kind'] == 'P':
            return True
        rotation = np.asarray(site['rotation_local'])
        offsets = [i*settings.pad_half_width_m*rotation[:,0] + j*settings.pad_half_height_m*rotation[:,2]
                   for i,j in product((-1,1),repeat=2)]
        return all(self.on_handle(site['link'], center+offset)
                   for center in site['pad_centers_local_m'] for offset in offsets)
