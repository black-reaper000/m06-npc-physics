import unittest, xml.etree.ElementTree as ET, numpy as np
from logic import threat, segment_box, ik_delta, OBSTACLES
from scene import add_scene, PLAYER, CRATE
class Tests(unittest.TestCase):
    def sense(self,p,v,**kw):
        return threat([0,0,1],[0,0,0],p,v,[0,0,1.6],[1,0,0],obstacles=kw.pop('obstacles',()),**kw)
    def test_approach(self): self.assertEqual(self.sense([1.5,0,.77],[-2,0,0])['state'],'PLAYER_BRACE')
    def test_receding(self): self.assertEqual(self.sense([1,0,.77],[2,0,0])['state'],'PERSONAL_SPACE')
    def test_miss(self): self.assertEqual(self.sense([1.6,0,.77],[0,2,0])['state'],'OBSERVE')
    def test_occluded(self): self.assertFalse(self.sense([2,0,.77],[-2,0,0],obstacles=[('wall',[1,0,1],[.1,1,1])])['visible'])
    def test_rear(self): self.assertFalse(self.sense([-1.5,0,.77],[2,0,0])['visible'])
    def test_touch(self): self.assertEqual(self.sense([-1,0,.77],[0,0,0],touching=True)['state'],'CONTACT')
    def test_wall(self): self.assertEqual(threat([2.5,0,1],[1,0,0],[0,0,.77],[0,0,0],[2.5,0,1.6],[1,0,0])['state'],'WALL_BRACE')
    def test_overlap(self): self.assertTrue(np.isfinite(self.sense([0,0,.77],[0,0,0])['closest_time']))
    def test_intersect(self):
        self.assertAlmostEqual(segment_box([0,0,0],[4,0,0],[2,0,0],[1,1,1]),.25)
        self.assertIsNone(segment_box([0,2,0],[4,2,0],[2,0,0],[1,1,1]))
    def test_ik(self):
        self.assertLessEqual(np.linalg.norm(ik_delta(np.eye(3),[10,0,0])),.35000001)
        self.assertTrue(np.allclose(ik_delta(np.zeros((3,7)),[1,1,1]),0))
    def test_scene(self):
        root=ET.fromstring('<mujoco><worldbody><body name="robot"/><body name="projectile_0"/></worldbody></mujoco>'); add_scene(root)
        self.assertEqual([x.get('name') for x in root.findall('worldbody/body')],['robot','projectile_0',PLAYER,CRATE]); self.assertEqual(len(root.findall('worldbody/geom')),3)
        self.assertEqual(len(root.findall('worldbody/body/freejoint')),2)
    def test_native_xml(self):
        try: import mujoco as mj
        except ImportError: self.skipTest('MuJoCo not installed')
        root=ET.fromstring('<mujoco><worldbody><geom type="plane" size="0 0 .1"/></worldbody></mujoco>'); add_scene(root)
        m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode')); d=mj.MjData(m)
        self.assertEqual(m.nv,12); self.assertEqual(m.nu,0); self.assertAlmostEqual(m.body_mass[m.body(PLAYER).id],65)
        for _ in range(100): mj.mj_step(m,d)
        self.assertTrue(np.isfinite(d.qpos).all())
if __name__=='__main__': unittest.main()
