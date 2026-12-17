"""Windows held-key input, independent of the MuJoCo passive viewer callback."""
import ctypes
import os
import numpy as np

DIRECTIONS = {'W':(1,0),'S':(-1,0),'A':(0,1),'D':(0,-1),
              'UP':(1,0),'DOWN':(-1,0),'LEFT':(0,1),'RIGHT':(0,-1)}
COMMANDS = {'G','X','P','B'}
NATIVE_COMMANDS = {'R','J','Q','M','O','L'}
ALL_COMMANDS = COMMANDS | NATIVE_COMMANDS
CODES = {k:ord(k) for k in 'WASDGXPBRJQMOL'} | {'UP':0x26,'DOWN':0x28,'LEFT':0x25,'RIGHT':0x27}

def movement(keys):
    v=np.zeros(2)
    for aliases, direction in [(('W','UP'),(1,0)),(('S','DOWN'),(-1,0)),(('A','LEFT'),(0,1)),(('D','RIGHT'),(0,-1))]:
        if any(k in keys for k in aliases): v+=direction
    return v/max(1.,np.linalg.norm(v))*1.6

class KeyEdges:
    def __init__(self): self.previous=set()
    def update(self, keys):
        keys=set(keys); edges=(keys-self.previous)&ALL_COMMANDS; self.previous=keys
        return movement(keys),edges

class WindowsKeys:
    def __init__(self):
        self.available=os.name=='nt'; self.edges=KeyEdges()
        if self.available:
            from ctypes import wintypes
            self.u=ctypes.WinDLL('user32',use_last_error=True)
            self.u.GetForegroundWindow.restype=wintypes.HWND
            self.u.GetWindowTextW.argtypes=[wintypes.HWND,wintypes.LPWSTR,ctypes.c_int]
            self.u.GetWindowThreadProcessId.argtypes=[wintypes.HWND,ctypes.POINTER(wintypes.DWORD)]
            self.u.GetAsyncKeyState.argtypes=[ctypes.c_int]; self.u.GetAsyncKeyState.restype=ctypes.c_short
            self.pid_type=wintypes.DWORD
    def read(self):
        if not self.available: return False,set()
        hwnd=self.u.GetForegroundWindow(); title=ctypes.create_unicode_buffer(512); pid=self.pid_type()
        if not hwnd: return False,set()
        self.u.GetWindowThreadProcessId(hwnd,ctypes.byref(pid)); self.u.GetWindowTextW(hwnd,title,len(title))
        focused=pid.value==os.getpid() and ('mujoco' in title.value.lower())
        return focused,{k for k,v in CODES.items() if self.u.GetAsyncKeyState(v)&0x8000} if focused else set()

def drive_force(desired, velocity):
    """Bounded velocity servo with compensation for floor friction while moving."""
    desired=np.asarray(desired,float); velocity=np.asarray(velocity,float)
    speed=np.linalg.norm(desired)
    f=700*(desired-velocity)+(400*desired/speed if speed>1e-9 else 0.)
    return f*min(1.,1200/max(1e-9,np.linalg.norm(f)))
