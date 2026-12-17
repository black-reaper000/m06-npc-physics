"""Repeatable player proxy commands. Physical drive remains bounded by input_m05."""
import numpy as np
from logic import unit
CONTACT_SCENARIOS = ('front', 'rear', 'left', 'right')
SCENARIOS=('manual','approach','front','rear','left','right','near_miss','recede','idle')
def setup(name, f, rng, close_contact=False):
    f=unit(f); l=np.array([-f[1],f[0]])
    # Variation in distance and speed, paired by seed.
    if close_contact and name in CONTACT_SCENARIOS:
        distance = float(rng.uniform(.88, 1.08))
        speed = float(rng.uniform(1.85, 2.15))
    else:
        distance = float(rng.uniform(1.65, 2.05))
        speed = float(rng.uniform(1.3, 1.75))
    offset={'front':f,'rear':-f,'left':l,'right':-l,'recede':f,'idle':f,'near_miss':f}.get(name,f)*distance
    if name=='near_miss': offset=offset+1.05*l
    command=unit(-offset)*speed
    if name=='near_miss': command=-f*speed
    if name=='recede': command=f*speed
    if name in ('idle','manual'): command=np.zeros(2)
    return offset,command

def scripted_velocity(name,elapsed,command):
    # Two seconds of action, then release. No teleportation or NPC control.
    return command.copy() if name not in ('manual','approach') and 0<=elapsed<2.0 else np.zeros(2)
