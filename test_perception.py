import unittest
import numpy as np
from perception import Box, Planner, sense_world, ray
from scenarios import setup, scripted_velocity

class Tests(unittest.TestCase):
    def raw(self,player=(1.8,0,.77),pv=(-2,0,0),boxes=(),p=(0,0,1),v=(0,0,0),contacts=(),height=1,forward=(1,0,0)):
        return sense_world(p,v,[p[0],p[1],1.6],forward,player,pv,boxes,contacts,height)
    def plan(self,**kw): return Planner().update(self.raw(**kw),kw.get('p',(0,0,1)),1/30)
    def test_front(self): self.assertEqual(self.plan()['state'],'PLAYER_BRACE')
    def test_rear_blind(self): self.assertEqual(self.plan(player=(-1.8,0,.77),pv=(2,0,0))['state'],'TRACK_REFERENCE')
    def test_miss(self): self.assertEqual(self.plan(player=(1.8,0,.77),pv=(0,2,0))['state'],'OBSERVE')
    def test_recede(self): self.assertEqual(self.plan(player=(1.1,0,.77),pv=(2,0,0))['intent'],'RETREAT_REQUEST')
    def test_overlap(self): self.assertTrue(np.isfinite(self.plan(player=(0,0,1))['observation']).all())
    def test_occlusion(self):
        wall=Box.make('wall',[.9,0,1],[.1,1,1]); out=self.plan(boxes=[wall]); self.assertFalse(out['visible']); self.assertNotEqual(out['state'],'PLAYER_BRACE')
    def test_dynamic_occlusion(self):
        crate=Box.make('crate',[1,0,1.4],[.3,.3,.5]); self.assertFalse(self.plan(boxes=[crate])['visible']); crate.center[1]=2; self.assertTrue(self.plan(boxes=[crate])['visible'])
    def test_wall_target(self):
        wall=Box.make('wall',[.7,0,1],[.1,1,1]); out=self.plan(boxes=[wall],v=(1,0,0),player=(-2,0,1),pv=(0,0,0)); self.assertEqual(out['state'],'WALL_BRACE'); self.assertAlmostEqual(out['target'][0],.6)
    def test_moving_object(self):
        box=Box.make('crate',[.6,0,1],[.1,.1,.4],velocity=(-2,0,0)); self.assertEqual(self.plan(boxes=[box],player=(-2,0,1))['state'],'OBJECT_BRACE')
    def test_contact_blind(self):
        out=self.plan(player=(-1.8,0,.77),contacts=[dict(other='player',normal_N=20,position=[-.2,0,1])]); self.assertEqual(out['state'],'CONTACT'); self.assertLess(out['direction'][0],0)
    def test_down(self): self.assertEqual(self.plan(height=.3)['intent'],'RECOVER_REQUEST')
    def test_memory_expiry(self):
        planner=Planner(); planner.update(self.raw(),[0,0,1],.03); hidden=self.raw(player=(-2,0,.77)); out=planner.update(hidden,[0,0,1],.1); self.assertEqual(out['state'],'SEARCH'); self.assertEqual(out['observation'][1],1)
        for _ in range(5): out=planner.update(hidden,[0,0,1],.2)
        self.assertEqual(out['state'],'TRACK_REFERENCE'); self.assertEqual(out['observation'][2:6],[0,0,0,0])
    def test_memory_no_ground_truth_leak(self):
        a=Planner(); b=Planner(); a.update(self.raw(),[0,0,1],.03); b.update(self.raw(),[0,0,1],.03)
        x=a.update(self.raw(player=(-2,0,.77),pv=(4,1,0)),[0,0,1],.1); y=b.update(self.raw(player=(-3,0,.77),pv=(0,0,0)),[0,0,1],.1); self.assertEqual(x['observation'],y['observation'])
    def test_contact_memory(self):
        p=Planner(); p.update(self.raw(contacts=[dict(other='player',normal_N=20,position=[.2,0,1])]),[0,0,1],.03); self.assertEqual(p.update(self.raw(player=(-2,0,.77)),[0,0,1],.1)['state'],'CONTACT'); self.assertNotEqual(p.update(self.raw(player=(-2,0,.77)),[0,0,1],.2)['state'],'CONTACT')
    def test_reset(self):
        p=Planner(); p.update(self.raw(),[0,0,1],.03); p.reset(); self.assertEqual(p.update(self.raw(player=(-2,0,.77)),[0,0,1],.03)['state'],'TRACK_REFERENCE')
    def test_rays(self):
        box=Box.make('wall',[2,0,1],[.2,1,1]); out=self.plan(boxes=[box]); self.assertAlmostEqual(out['ray_distances'][4],1.8); self.assertEqual(len(out['observation']),31)
    def test_ground(self):
        step=Box.make('step',[.4,0,.1],[.2,.2,.1]); self.assertAlmostEqual(self.plan(boxes=[step])['ground_heights'][0],.2)
    def test_rotated_box(self):
        rot=np.array([[0,-1,0],[1,0,0],[0,0,1]]); box=Box.make('crate',[2,0,1],[.2,1,.3],rot); self.assertAlmostEqual(ray(np.array([0.,0.,1]),np.array([1.,0.,0]),[box])[0],1)
    def test_heading_invariance(self):
        a=self.plan(player=(1.8,0,.77),pv=(-2,0,0)); b=self.plan(player=(0,1.8,.77),pv=(0,-2,0),forward=(0,1,0)); np.testing.assert_allclose(a['observation'],b['observation'],atol=1e-9)
    def test_scenario_pair(self):
        a=setup('front',np.array([1.,0.]),np.random.default_rng(42)); b=setup('front',np.array([1.,0.]),np.random.default_rng(42)); np.testing.assert_equal(a,b)
    def test_script_stop(self):
        self.assertTrue(np.all(scripted_velocity('front',2.1,np.ones(2))==0)); self.assertTrue(np.all(scripted_velocity('front',1,np.ones(2))==1))
    def test_near_miss(self):
        offset,command=setup('near_miss',np.array([1.,0.]),np.random.default_rng(42)); self.assertGreater(offset[1],1); self.assertEqual(command[1],0)
if __name__=='__main__': unittest.main()
