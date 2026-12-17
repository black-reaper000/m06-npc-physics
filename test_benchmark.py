import unittest
from benchmark import validate, compare
class Tests(unittest.TestCase):
    def data(self):
        pose=dict(root_qpos=[0,0,1,1,0,0,0],root_qvel=[0]*6,joint_pos=[0]*52,joint_vel=[0]*52)
        metrics=dict(control_steps=180,initial_robot=pose,initial_player=[1,0,.77],first_player_contact_step=30,min_root_height=.8,reset_count=0,down_frames=0,reflex_frames=10,first_brace_step=15)
        return dict(status='step_limit',instances=[metrics])
    def test_complete(self): self.assertEqual(validate(self.data(),180),'complete')
    def test_incomplete(self): self.assertEqual(validate(self.data(),181),'incomplete')
    def test_invalid_spawn(self):
        d=self.data(); d['instances'][0]['spawn_fallback']=True; self.assertEqual(validate(d,180),'spawn_fallback')
    def test_pair(self):
        a,b=[dict(status='complete',metrics=self.data()['instances'][0]) for _ in range(2)]; self.assertEqual(compare(a,b)['status'],'initial_states_match'); b['metrics']['initial_player'][0]=2; self.assertEqual(compare(a,b)['status'],'initial_states_differ')
    def test_failed_pair(self): self.assertEqual(compare(dict(status='timeout'),dict(status='complete'))['status'],'not_comparable')
