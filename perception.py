"""M05.2: geometry-aware observations and a bounded, time-aware intent planner.
No simulator dependency; positions in metres, velocities in m/s, Z up.
Box geometry is sampled from MuJoCo on each control tick by the adapter.
"""
from dataclasses import dataclass
import math
import numpy as np
from logic import unit, segment_box

RANGE=5.0
ANGLES=np.deg2rad(np.arange(-180,180,45))
STATES=('TRACK_REFERENCE','OBSERVE','PERSONAL_SPACE','PLAYER_BRACE','WALL_BRACE','OBJECT_BRACE','CONTACT','AVOID_OBSTACLE','SEARCH','DOWN')
@dataclass
class Box:
    name: str
    center: np.ndarray
    half: np.ndarray
    rotation: np.ndarray
    velocity: np.ndarray
    @classmethod
    def make(cls,name,center,half,rotation=None,velocity=(0,0,0)):
        return cls(name,np.asarray(center,float),np.asarray(half,float),np.eye(3) if rotation is None else np.asarray(rotation,float).reshape(3,3),np.asarray(velocity,float))
    def intersect(self,a,b):
        return segment_box(self.rotation.T@(a-self.center),self.rotation.T@(b-self.center),np.zeros(3),self.half)
    def nearest(self,p):
        q=self.rotation.T@(p-self.center)
        c=np.clip(q,-self.half,self.half)
        if np.all(np.abs(q)<self.half):
            i=int(np.argmin(self.half-np.abs(q))); c[i]=self.half[i]*(1 if q[i]>=0 else -1)
        return self.center+self.rotation@c

def ray(origin, direction, boxes, limit=RANGE):
    end=origin+unit(direction)*limit
    best=limit; name=None
    for b in boxes:
        t=b.intersect(origin,end)
        if t is not None and t*limit<best: best=t*limit; name=b.name
    return float(best),name

def heading(forward):
    f=unit(np.asarray(forward,float)[:2]); f=f if np.linalg.norm(f)>.5 else np.array([1.,0.]); return f,np.array([-f[1],f[0]])

def closest(d,v,horizon=1.2):
    t=float(np.clip(-d@v/max(v@v,1e-12),0,horizon)); return t,float(np.linalg.norm(d+t*v)),float(-d@v/max(np.linalg.norm(d),1e-12))

def sense_world(p,v,eye,forward,player,pv,boxes,contacts=(),height=1.0):
    p,v,eye,player,pv=map(lambda x:np.asarray(x,float),(p,v,eye,player,pv)); f,l=heading(forward)
    d=player[:2]-p[:2]; rel=pv[:2]-v[:2]; dist=float(np.linalg.norm(d)); t,miss,closing=closest(d,rel)
    # Cast to two points on the capsule; visible if either sample is clear.
    targets=[player+np.array([0,0,z]) for z in (.25,.50)]
    occluded=all(any(b.intersect(eye,target) is not None for b in boxes) for target in targets)
    visible=dist<RANGE and not occluded and (dist<.1 or unit(d)@f>=math.cos(math.radians(110)))
    # Proximity probes are deliberately 360-degree, not visual awareness.
    rays=[]; hit_names=[]
    for z in (.28, .95):
        origin=np.array([p[0],p[1],z])
        for a in ANGLES:
            h=f*math.cos(a)+l*math.sin(a); dist_ray,name=ray(origin,np.r_[h,0.],boxes)
            rays.append(dist_ray); hit_names.append(name)
    # Ground top heights in four forward / lateral sample positions; flat ground assumed z=0.
    ground=[]
    for off in (.4*f,.8*f,.4*l,-.4*l):
        origin=np.r_[p[:2]+off,2.5]; depth,_=ray(origin,np.array([0.,0.,-1.]),boxes,2.5); ground.append(max(0.,2.5-depth))
    # Threatening surfaces near torso. Low objects are detected via low probes but not hand targets.
    candidates=[]
    for b in boxes:
        torso=np.r_[p[:2],max(.6,min(1.2,p[2]+.2))]; point=b.nearest(torso); delta=point[:2]-p[:2]; gap=float(np.linalg.norm(delta)); dir=unit(delta)
        if abs(point[2]-torso[2])>.28 or gap<1e-8: continue
        speed=float((v[:2]-b.velocity[:2])@dir)
        if gap<.85 and speed>.15: candidates.append((gap/max(speed,.15),gap,b.name,point,dir))
    surface=min(candidates,key=lambda x:x[0]) if candidates else None
    external=[e for e in contacts if e.get('normal_N',0)>1. and e.get('other')!='ground']
    contact=max(external,key=lambda e:e['normal_N']) if external else None
    return dict(visible=bool(visible),occluded=bool(occluded),distance=dist,closing=closing,closest_time=t,closest_distance=miss,player_relative=d,player_velocity=pv[:2],relative_velocity=rel,forward=f,lateral=l,rays=rays,hit_names=hit_names,ground=ground,surface=surface,contact=contact,height=float(height))

class Planner:
    """Bounded observation memory; explicit intent not a learned policy."""
    def __init__(self): self.reset()
    def reset(self): self.age=10.; self.last_position=None; self.last_velocity=np.zeros(2); self.contact_age=10.; self.last_contact_dir=np.zeros(2); self.last_contact_target=None
    def update(self,raw,p,dt):
        p=np.asarray(p,float); dt=float(np.clip(dt,0,.2)); f,l=raw['forward'],raw['lateral']; self.age+=dt; self.contact_age+=dt
        if raw['visible']:
            self.last_position=p[:2]+raw['player_relative']; self.last_velocity=raw['player_velocity'].copy(); self.age=0.
        remembered=self.last_position is not None and self.age<=.75
        estimated=(self.last_position+self.last_velocity*self.age-p[:2]) if remembered else np.zeros(2)
        contact=raw['contact']; surface=raw['surface']; target=None; direction=np.zeros(2); state='TRACK_REFERENCE'; intent='TRACK'; confidence=0.
        if contact is not None:
            point=np.array(contact['position'],float); self.last_contact_dir=unit(point[:2]-p[:2]); self.contact_age=0.; self.last_contact_target=point
        danger=raw['visible'] and raw['distance']<2.2 and raw['closing']>.25 and raw['closest_distance']<.65 and raw['closest_time']<1.
        if raw['height']<.48: state,intent='DOWN','RECOVER_REQUEST'
        elif self.contact_age<.18:
            state,intent,direction='CONTACT','BRACE',self.last_contact_dir; target=self.last_contact_target; confidence=1.
        elif surface is not None and (not danger or surface[0]<raw['closest_time']):
            _,_,name,target,direction=surface; state='OBJECT_BRACE' if 'crate' in name else 'WALL_BRACE'; intent='BRACE'; confidence=.9
        elif danger:
            state,intent='PLAYER_BRACE','BRACE'; direction=unit(raw['player_relative']); confidence=.9
        elif raw['visible'] and raw['distance']<1.5:
            state,intent='PERSONAL_SPACE','RETREAT_REQUEST'; direction=-unit(raw['player_relative']); confidence=.8
        elif min(raw['rays'][3:6])<.6:
            state,intent='AVOID_OBSTACLE','AVOID_REQUEST'; direction=l if raw['rays'][6]>=raw['rays'][2] else -l; confidence=.7
        elif raw['visible']:
            state,intent,direction='OBSERVE','LOOK_REQUEST',unit(raw['player_relative']); confidence=.8
        elif remembered:
            state,intent,direction='SEARCH','LOOK_REQUEST',unit(estimated); confidence=max(0.,1.-self.age/.75)
        # Visible or short-lived memory only in policy features; raw ground truth stays in diagnostic telemetry.
        player_known=bool(raw['visible'] or remembered)
        eg=lambda vec:[float(vec@f),float(vec@l)]
        player_features=eg(estimated) if player_known else [0.,0.]
        vel_features=eg(self.last_velocity) if player_known else [0.,0.]
        vector=[float(raw['visible']),float(remembered),*np.clip(np.array(player_features)/RANGE,-1,1),*np.clip(np.array(vel_features)/4,-1,1),min(self.age,.75)/.75,float(self.contact_age<.18),*eg(self.last_contact_dir if self.contact_age<.18 else np.zeros(2)),*np.array(raw['rays'])/RANGE,*np.clip(np.array(raw['ground'])/2.5,0,1),float(np.clip(raw['height']/2,0,1))]
        assert len(vector)==31
        return dict(state=state,intent=intent,direction=direction.tolist(),target=None if target is None else target.tolist(),confidence=confidence,visible=raw['visible'],occluded=raw['occluded'],distance=raw['distance'],closing=raw['closing'],closest_time=raw['closest_time'],closest_distance=raw['closest_distance'],ray_distances=raw['rays'],ray_hits=raw['hit_names'],ground_heights=raw['ground'],player_memory_age=float(min(self.age,10)),observation=[float(x) for x in vector])
