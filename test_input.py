import unittest
import numpy as np
from input_m05 import movement, KeyEdges, drive_force
from run_m05 import Sandbox
from types import SimpleNamespace

class Tests(unittest.TestCase):
    def test_direction(self):
        for k, v in [('W',(1.6,0)),('S',(-1.6,0)),('A',(0,1.6)),('D',(0,-1.6))]: np.testing.assert_allclose(movement({k}),v)
    def test_release(self): np.testing.assert_allclose(movement(set()),[0,0])
    def test_diagonal(self): self.assertAlmostEqual(np.linalg.norm(movement({'W','D'})),1.6)
    def test_opposites(self): np.testing.assert_allclose(movement({'W','S','A','D'}),[0,0])
    def test_aliases(self): np.testing.assert_allclose(movement({'W','UP'}),[1.6,0])
    def test_toggle(self):
        e=KeyEdges(); self.assertEqual(e.update({'G'})[1],{'G'}); self.assertEqual(e.update({'G'})[1],set()); e.update(set()); self.assertEqual(e.update({'G'})[1],{'G'})
    def test_drive(self):
        # At rest on flat ground the original force was below the friction estimate.
        self.assertGreater(drive_force([1.6,0],[0,0])[0],.8*65*9.81)
        self.assertLessEqual(np.linalg.norm(drive_force([1.6,0],[-10,0])),1200.00001)
        np.testing.assert_allclose(drive_force([0,0],[0,0]),[0,0]); self.assertLess(drive_force([0,0],[1,0])[0],0)
    def test_held_and_release(self):
        box=self.make_box(); box.keyboard.keys={'W'}; box.read_keys(['W'],False); np.testing.assert_allclose(box.held,[1.6,0]); self.assertFalse(box.auto); box.keyboard.keys=set(); box.read_keys([],False); np.testing.assert_allclose(box.held,[0,0]); self.assertEqual(box.until,0)
    def test_queued_toggle_not_twice(self):
        box=self.make_box(); box.auto=False; box.keyboard.keys={'G'}; box.read_keys(['G'],False); self.assertTrue(box.auto); box.read_keys(['G'],False); self.assertTrue(box.auto); box.keyboard.keys=set(); box.read_keys([],False); box.keyboard.keys={'G'}; box.read_keys(['G'],False); self.assertFalse(box.auto)
    def test_focus_loss(self):
        box=self.make_box(); box.keyboard.keys={'W'}; box.read_keys([],False); box.keyboard.focus=False; box.read_keys([],False); np.testing.assert_allclose(box.held,[0,0]); self.assertEqual(box.until,0)
    def test_callback_fallback(self):
        box=self.make_box(); box.keyboard.focus=False; box.read_keys(['W'],False); self.assertGreater(box.until,0); np.testing.assert_allclose(box.manual,[1.6,0])
    def test_native_command(self):
        box=self.make_box(); box.keyboard.keys={'J'}; box.read_keys(['J'],False); box.read_keys(['J'],False); self.assertEqual(box.native_events,['J'])
    def make_box(self):
        b=Sandbox.__new__(Sandbox); b.keyboard=SimpleNamespace(available=True,edges=KeyEdges(),focus=True,keys=set()); b.keyboard.read=lambda:(b.keyboard.focus,b.keyboard.keys if b.keyboard.focus else set()); b._previous_command_keys=set(); b.held=np.zeros(2); b.manual=np.zeros(2); b.until=0; b.auto=True; b.reflex=False; b.needs_spawn=False; b.last_input=''; b.input_count=0; b.input_seen={}; b.d=SimpleNamespace(time=0.); b.native_events=[]; b.sim=SimpleNamespace(user_interface=SimpleNamespace(handle_key_press=b.native_events.append)); return b
if __name__=='__main__': unittest.main()
