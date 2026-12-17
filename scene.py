"""Extend MJCF without adding robot actuators or modifying upstream files."""
import xml.etree.ElementTree as ET
from logic import OBSTACLES
PLAYER='projectile_m05_player'
CRATE='projectile_m05_crate'
def vec(x): return ' '.join(map(str,x))
def add_scene(root):
    world=root.find('worldbody')
    if world is None: raise ValueError('No worldbody')
    for name,center,half in OBSTACLES:
        ET.SubElement(world,'geom',name=name,type='box',pos=vec(center),size=vec(half),rgba='.48 .52 .57 1',contype='1',conaffinity='1',friction='.8 .02 .001')
    # Both are appended AFTER the native projectiles so native qpos slices stay intact.
    # The prefix is required by the pinned backend's body-order filtering.
    for name,position,shape,size,mass,color in (
        (PLAYER,'-8 0 .77','capsule','.24 .52','65','.12 .85 .48 1'),
        (CRATE,'1.8 1.5 .27','box','.26 .26 .26','12','.92 .55 .16 1')):
        body=ET.SubElement(world,'body',name=name,pos=position)
        ET.SubElement(body,'freejoint',name=name+'_free')
        ET.SubElement(body,'geom',name=name+'_geom',type=shape,size=size,mass=mass,rgba=color,contype='1',conaffinity='1',friction='.8 .02 .001')
