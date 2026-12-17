"""Independent M05 perception and reflex math. MuJoCo uses Z up."""
import math
import numpy as np

PLAYER_RADIUS = .24
# name, center, half extents; world coordinates, not relative to the NPC.
OBSTACLES = (
    ('m05_wall', (3.0, 0., 1.0), (.12, 2.2, 1.0)),
    ('m05_barrier', (-2.0, 2.7, .45), (.65, .25, .45)),
    ('m05_step', (0., -3.0, .10), (.65, .42, .10)),
)

def cap(v, maximum):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v * min(1., maximum / max(n, 1e-12))

def unit(v):
    v = np.asarray(v, dtype=float)
    return v / max(np.linalg.norm(v), 1e-12)

def segment_box(a, b, center, half):
    """Return first segment intersection fraction, or None."""
    a, b, c, h = map(lambda x: np.asarray(x, dtype=float), (a,b,center,half))
    lo, hi = 0., 1.
    for p, d, low, high in zip(a, b-a, c-h, c+h):
        if abs(d) < 1e-10:
            if p < low or p > high: return None
        else:
            t0,t1 = sorted(((low-p)/d,(high-p)/d))
            lo,hi = max(lo,t0),min(hi,t1)
            if lo > hi: return None
    return lo

def threat(npc, nv, player, pv, eye, forward, obstacles=OBSTACLES, touching=False):
    npc,nv,player,pv,eye,forward = map(lambda a:np.asarray(a,dtype=float), (npc,nv,player,pv,eye,forward))
    d = player[:2]-npc[:2]; v = pv[:2]-nv[:2]
    dist = float(np.linalg.norm(d)); speed2 = float(v@v)
    t = float(np.clip(-d@v/max(speed2,1e-12),0,1.2))
    miss = float(np.linalg.norm(d+t*v))
    closing = float(-d@v/max(dist,1e-12))
    blocked = any(segment_box(eye,player,c,h) is not None for _,c,h in obstacles)
    # 220 degree horizontal field, no vision through static boxes.
    visible = dist < 5 and not blocked and (dist < .1 or unit(d)@unit(forward[:2]) >= math.cos(math.radians(110)))
    nearest = None
    for name,c,h in obstacles:
        if c[2]+h[2] < .55: continue
        c,h = np.asarray(c),np.asarray(h)
        delta = np.clip(npc[:2],c[:2]-h[:2],c[:2]+h[:2])-npc[:2]
        gap = float(np.linalg.norm(delta))
        if nearest is None or gap<nearest[0]: nearest=(gap,delta,name)
    wall = nearest and nearest[0]<.75 and nv[:2]@unit(nearest[1])>.15
    danger = (visible and dist<2.2 and closing>.25 and miss<.65 and t<1.0)
    if touching: state,direction = 'CONTACT',unit(d)
    elif wall: state,direction = 'WALL_BRACE',unit(nearest[1])
    elif danger: state,direction = 'PLAYER_BRACE',unit(d+t*v if np.linalg.norm(d+t*v)>.15 else d)
    elif visible and dist<1.5: state,direction = 'PERSONAL_SPACE',unit(d)
    elif visible: state,direction = 'OBSERVE',unit(d)
    else: state,direction = 'TRACK_REFERENCE',np.zeros(2)
    return dict(state=state, visible=bool(visible), occluded=bool(blocked), distance=dist, closing=closing, closest_time=t, closest_distance=miss, direction=direction.tolist(), wall_distance=None if nearest is None else nearest[0])

def ik_delta(jac, error, damping=.12, max_norm=.35):
    jac=np.asarray(jac,dtype=float); error=np.asarray(error,dtype=float)
    return cap(jac.T@np.linalg.solve(jac@jac.T+damping*damping*np.eye(jac.shape[0]),error),max_norm)
