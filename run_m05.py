"""Nonpersistent adapter for the installed ProtoMotions MuJoCo inference path."""
import argparse, json, os, sys, subprocess, time, random
from pathlib import Path
from contextlib import nullcontext
import numpy as np
from logic import cap, unit, threat, ik_delta, OBSTACLES
from scene import add_scene, PLAYER, CRATE
from motor_interface import (ARM_CAP_RAD, RECOVERY_CAP_RAD, SCHEMA_VERSION,
                             MotorObservation, RecoveryCommand,
                             compose_targets, goal_vector)
from perception import Box, Planner, sense_world
from scenarios import SCENARIOS, setup, scripted_velocity
from input_m05 import WindowsKeys, movement, DIRECTIONS, COMMANDS, NATIVE_COMMANDS, ALL_COMMANDS, drive_force

REV='ad3be4df7d0841c30d2cb1e26d2a60262ce43b6d'
CKPT='data/pretrained_models/motion_tracker/anatomic_soma_bones_fsq/inference_last.ckpt'
MOTION='data/motion_for_trackers/anatomic_soma_bones_seed_mini.pt'
class Finished(Exception): pass
class TrialTerminated(Exception): pass

class Sandbox:
    def __init__(self, sim, args, mj, stream, residual_policy=None):
        self.sim,self.args,self.mj,self.stream=sim,args,mj,stream
        self.m,self.d=sim.model,sim.data
        self.root=self.m.body(sim._body_names[0]).id
        self.player=self.m.body(PLAYER).id; self.crate=self.m.body(CRATE).id
        self.robot_ids={self.m.body(name).id for name in sim._body_names}
        self.qp=int(self.m.jnt_qposadr[self.m.body_jntadr[self.player]])
        self.qv=int(self.m.jnt_dofadr[self.m.body_jntadr[self.player]])
        self.head=self.m.body('Head').id
        self.arms=[]
        for side in ('Left','Right'):
            ids=[]
            for i in range(self.m.njnt):
                name=mj.mj_id2name(self.m,mj.mjtObj.mjOBJ_JOINT,i) or ''
                if name.startswith((side+'Shoulder_',side+'Arm_',side+'ForeArm_')):
                    ids.append(i)
            dofs=np.array([self.m.jnt_dofadr[i] for i in ids],dtype=int)
            if not len(dofs) or min(dofs)<6 or max(dofs)>=6+sim._num_actuated_dofs: raise RuntimeError('Unexpected arm DOF mapping')
            self.arms.append((side,self.m.body(side+'Hand').id,dofs,np.array(ids,dtype=int)))
        self.residual_policy = residual_policy
        joint_ids = np.concatenate([arm[3] for arm in self.arms])
        self.arm_indices = np.concatenate([arm[2] - 6 for arm in self.arms])
        self.arm_limits = self.m.jnt_range[joint_ids].copy()
        self.arm_limited = self.m.jnt_limited[joint_ids].astype(bool)
        self.motor_mode = 'none'
        if getattr(residual_policy, 'uses_recovery', False):
            self.body_indices = np.arange(sim._num_actuated_dofs)
            joint_ids = self.m.dof_jntid[self.body_indices + 6]
            if not np.array_equal(self.m.jnt_dofadr[joint_ids], self.body_indices + 6):
                raise RuntimeError('Recovery requires one native hinge per motor DOF')
            self.body_limits = self.m.jnt_range[joint_ids].copy()
            self.body_limited = self.m.jnt_limited[joint_ids].astype(bool)
            self.support_parts = [self.m.body(name).id for name in
                                  ('LeftHand', 'RightHand', 'LeftFoot', 'RightFoot')]
            self.support_groups = {
                body: i for i, part in enumerate(self.support_parts)
                for body in self.robot_ids
                if body == part or int(self.m.body_parentid[body]) == part
            }
        self.previous_residual = np.zeros(sim._num_actuated_dofs)
        self.step=0; self.episode=0; self.needs_spawn=True; self.manual=np.zeros(2); self.until=0.; self.auto=args.scenario=='approach'; self.reflex=args.reflex
        self.keyboard=WindowsKeys(); self._previous_command_keys=set(); self.held=np.zeros(2); self.last_input=''; self.input_count=0; self.input_seen={}; self.start=float(self.d.time); self.last=''; self.contact_frames=0; self.peak=0.; self.elapsed=0.; self.last_time=float(self.d.time); self.total_steps=0; self.observed=set(); self.reflex_frames=0; self.current=None; self.applied=np.zeros(sim._num_actuated_dofs); self.blend=0.; self.last_brace_direction=np.zeros(2)
        self.planner=Planner(); self.rng=np.random.default_rng(args.seed); self.script_command=np.zeros(2); self.script_active=args.scenario not in ('manual','approach'); self.reset_count=0; self.down_frames=0; self.brace_frames=0; self.first_contact=None; self.first_player_contact=None; self.first_brace=None; self.initial_height=None; self.min_height=None; self.brace_target=None; self.pre_obs=None; self.spawn_fallback=False; self.spawn_step=0; self.pre_body=None; self.initial_robot=None; self.initial_player=None
        self.scene_geom_ids=[i for i in range(self.m.ngeom) if (mj.mj_id2name(self.m,mj.mjtObj.mjOBJ_GEOM,i) or '').startswith('m05_') or self.m.geom_bodyid[i]==self.crate]
        print('[M05.2] Hold W/A/S/D or arrows for world-axis movement; X stop; G auto approach; P respawn props; B reflex toggle; R native reset; J native projectile; Q quit.',flush=True)
    def spawn(self):
        p=self.d.qpos[:3].copy(); mat=self.d.xmat[self.root].reshape(3,3); f=unit(mat[:2,0 if self.args.forward_axis=='x' else 1]); lateral=np.array([-f[1],f[0]]); candidates=[1.7*f,-1.7*f,1.7*lateral,-1.7*lateral] if np.linalg.norm(f)>.5 else [np.array(v) for v in ((-1.7,0),(1.7,0),(0,-1.7),(0,1.7))]
        def safe(x): return all(np.any(np.abs(x-np.array(c[:2]))>np.array(h[:2])+.45) for _,c,h in OBSTACLES)
        offset=next((v for v in candidates if safe(p[:2]+v)),candidates[0])
        if self.script_active:
            proposed,self.script_command=setup(self.args.scenario,f if np.linalg.norm(f)>.5 else np.array([1.,0.]),self.rng,self.args.close_contact)
            if safe(p[:2]+proposed): offset=proposed
            else: self.spawn_fallback=True; print('[M05.2] WARNING scripted spawn obstructed; trial not valid for directional comparison',flush=True)
        self.d.qpos[self.qp:self.qp+7]=[* (p[:2]+offset),.77,1,0,0,0]; self.d.qvel[self.qv:self.qv+6]=0
        cq=int(self.m.jnt_qposadr[self.m.body_jntadr[self.crate]]); cv=int(self.m.jnt_dofadr[self.m.body_jntadr[self.crate]])
        off=next((v for v in [np.array((1.5,1.4)),np.array((-1.5,-1.4)),np.array((1.5,-1.4)),np.array((-2.,1.5))] if safe(p[:2]+v) and np.linalg.norm(v-offset)>.8),None)
        if off is None:
            self.spawn_fallback=True; off=np.array([0.,-8.]); print('[M05.2] WARNING no valid nearby crate spawn',flush=True)
        self.d.qpos[cq:cq+7]=[*(p[:2]+off),.27,1,0,0,0]; self.d.qvel[cv:cv+6]=0
        self.spawn_step=self.total_steps; self.planner.reset(); self.brace_target=None; self.d.xfrc_applied[self.player]=0; self.mj.mj_forward(self.m,self.d); self.needs_spawn=False; self.manual[:]=0; self.held[:]=0; self.until=0.; self.blend=0.; self.last_brace_direction[:]=0; self.last=''; self.episode+=1; self.start=float(self.d.time)
        print('[M05] props spawned near NPC at',p[:2].round(2),'(walls are fixed near world origin)',flush=True)
    def key(self,k):
        k=k.upper()
        if k not in DIRECTIONS and k not in COMMANDS: return False
        self.input_count+=1; self.input_seen[k]=self.input_seen.get(k,0)+1
        if k in DIRECTIONS:
            self.script_active=False; self.auto=False; self.manual=movement({k}); self.until=float(self.d.time)+.45
        elif k=='X': self.script_active=False; self.auto=False; self.manual[:]=0; self.held[:]=0; self.until=0.
        elif k=='G': self.script_active=False; self.auto=not self.auto; self.start=float(self.d.time); print('[M05] auto approach:',self.auto,flush=True)
        elif k=='P': self.needs_spawn=True
        elif k=='B' and self.residual_policy is None: self.reflex=not self.reflex; print('[M05] reflex',self.reflex,flush=True)
        if k in COMMANDS: print('[M05 INPUT]',k,flush=True)
        return True
    def read_keys(self, queued, native):
        focused, keys=self.keyboard.read()
        held, edges=self.keyboard.edges.update(keys)
        # Viewer discrete events supplement polling, including short taps. A set
        # prevents a command from toggling twice in the same physics step.
        events={str(k).upper() for k in queued}
        if self.keyboard.available and focused:
            # Use polling edges only for keys still held; use callback for taps
            # that were released before the next physics step.
            commands=edges | ((events & ALL_COMMANDS)-keys-self._previous_command_keys)
            self._previous_command_keys=keys & ALL_COMMANDS
            # With true held input, release immediately; short taps still get
            # a brief simulation-time pulse if the callback arrives alone.
            self.held=held
            if keys & DIRECTIONS.keys():
                self.script_active=False; self.auto=False; self.manual[:]=0; self.until=0.
            elif not (keys & DIRECTIONS.keys()) and events & DIRECTIONS.keys():
                for k in sorted(events & DIRECTIONS.keys()): self.key(k)
        elif not native and (events or not self.keyboard.available):
            # A queued viewer press itself proves that the viewer received input.
            self.held[:]=0; commands=events & ALL_COMMANDS
            for k in sorted(events & DIRECTIONS.keys()): self.key(k)
        else:
            self.held[:]=0; self.manual[:]=0; self.until=0.; self._previous_command_keys=set(); commands=set()
        for k in ('G','B','P','X'):
            if k in commands: self.key(k)
        if not native:
            for k in sorted(commands & NATIVE_COMMANDS): self.sim.user_interface.handle_key_press(k); print('[M05 INPUT]',k,flush=True)
        label='held '+str(np.round(self.held,2).tolist()) if np.linalg.norm(self.held)>0 else 'released'
        if label!=self.last_input:
            print('[M05 INPUT]',label,flush=True); self.last_input=label
            if np.linalg.norm(self.held)>0:
                self.input_count+=1; self.input_seen['held_movement']=self.input_seen.get('held_movement',0)+1
        return focused
    def contacts(self):
        events=[]; f=np.zeros(6)
        for i in range(self.d.ncon):
            c=self.d.contact[i]; g1,g2=int(c.geom1),int(c.geom2); b1,b2=int(self.m.geom_bodyid[g1]),int(self.m.geom_bodyid[g2])
            if b1 in self.robot_ids and b2 not in self.robot_ids: robot,other,geom=b1,b2,g2
            elif b2 in self.robot_ids and b1 not in self.robot_ids: robot,other,geom=b2,b1,g1
            else: continue
            name=self.mj.mj_id2name(self.m,self.mj.mjtObj.mjOBJ_GEOM,geom) or ''
            if other not in (self.player,self.crate) and not name.startswith('m05_'): continue
            self.mj.mj_contactForce(self.m,self.d,i,f)
            events.append({'part':self.mj.mj_id2name(self.m,self.mj.mjtObj.mjOBJ_BODY,robot),'other':'player' if other==self.player else 'crate' if other==self.crate else name,'normal_N':float(max(0.,f[0])), 'position':c.pos.tolist()})
        return events
    def sense(self,events,dt):
        p=self.d.qpos[:3]; v=self.d.qvel[:3]; pp=self.d.qpos[self.qp:self.qp+3]; pv=self.d.qvel[self.qv:self.qv+3]; eye=self.d.xpos[self.head]; mat=self.d.xmat[self.root].reshape(3,3)
        forward=mat[:,0] if self.args.forward_axis=='x' else mat[:,1]
        boxes=[]
        for gid in self.scene_geom_ids:
            bid=int(self.m.geom_bodyid[gid]); vel=np.zeros(6)
            if bid: self.mj.mj_objectVelocity(self.m,self.d,self.mj.mjtObj.mjOBJ_BODY,bid,vel,0)
            boxes.append(Box.make(self.mj.mj_id2name(self.m,self.mj.mjtObj.mjOBJ_GEOM,gid),self.d.geom_xpos[gid],self.m.geom_size[gid],self.d.geom_xmat[gid],vel[3:]))
        raw=sense_world(p,v,eye,forward,pp,pv,boxes,events,height=p[2])
        return self.planner.update(raw,p,dt)
    def before(self):
        if self.needs_spawn: self.spawn()
        self.applied[:]=0
        p=self.d.qpos[self.qp:self.qp+3]; v=self.d.qvel[self.qv:self.qv+3]
        delta=self.d.qpos[:2]-p[:2]
        if self.script_active: desired=scripted_velocity(self.args.scenario,(self.total_steps-self.spawn_step)*float(self.m.opt.timestep)*self.sim.decimation,self.script_command)
        elif self.auto: desired=unit(delta)*1.6 if np.linalg.norm(delta)>.3 else np.zeros(2)
        elif np.linalg.norm(self.held)>0: desired=self.held
        elif self.d.time<self.until: desired=self.manual
        else: desired=np.zeros(2)
        self.desired=desired.copy(); self.d.xfrc_applied[self.player,:2]=drive_force(desired,v[:2])
        self.d.xfrc_applied[self.player,2]=0
        up=self.d.xmat[self.player].reshape(3,3)[:,2]; vel=np.zeros(6)
        self.mj.mj_objectVelocity(self.m,self.d,self.mj.mjtObj.mjOBJ_BODY,self.player,vel,0)
        self.d.xfrc_applied[self.player,3:]=cap(240*np.cross(up,[0,0,1])-35*vel[:3],220)
        dt=max(float(self.m.opt.timestep)*self.sim.decimation,1e-6)
        self.current=self.sense(self.contacts(),dt); self.pre_obs=self.current; self.pre_body=dict(root_qpos=self.d.qpos[:7].tolist(),root_qvel=self.d.qvel[:6].tolist(),joint_pos=self.d.qpos[7:7+self.sim._num_actuated_dofs].tolist(),joint_vel=self.d.qvel[6:6+self.sim._num_actuated_dofs].tolist())
        if self.initial_robot is None:
            self.initial_robot = self.pre_body
            self.initial_player = p.tolist()
            crate_joint = self.m.body_jntadr[self.crate]
            crate_pos = int(self.m.jnt_qposadr[crate_joint])
            crate_vel = int(self.m.jnt_dofadr[crate_joint])
            self.initial_scene = dict(
                player_pose=self.d.qpos[self.qp:self.qp+7].tolist(),
                player_velocity=v.tolist(),
                crate_pose=self.d.qpos[crate_pos:crate_pos+7].tolist(),
                crate_velocity=self.d.qvel[crate_vel:crate_vel+6].tolist(),
                script_command=self.script_command.tolist(),
            )
        active=self.reflex and self.current['intent']=='BRACE' and self.d.qpos[2]>.45
        if self.initial_height is None: self.initial_height=float(self.d.qpos[2])
        if self.current['intent']=='BRACE':
            self.brace_frames+=1
            if self.first_brace is None: self.first_brace=self.total_steps
        self.blend=float(np.clip(self.blend+(dt/.15 if active else -dt/.25),0,1)) if self.reflex else 0.
        if active:
            self.last_brace_direction=np.array(self.current['direction']); self.brace_target=self.current['target']
    def support_observation(self, rotation):
        contacts = np.zeros(4)
        for contact in self.d.contact[:self.d.ncon]:
            a, b = self.m.geom_bodyid[[contact.geom1, contact.geom2]]
            if b == 0 and a in self.support_groups:
                contacts[self.support_groups[a]] = 1
            if a == 0 and b in self.support_groups:
                contacts[self.support_groups[b]] = 1
        positions = (self.d.xpos[self.support_parts] - self.d.xpos[self.root]) @ rotation
        return np.concatenate((positions.ravel(), contacts))

    def motor_observation(self, original):
        rotation = self.d.xmat[self.root].reshape(3, 3)
        forward = unit(rotation[:2, 0 if self.args.forward_axis == 'x' else 1])
        if np.linalg.norm(forward) < .5:
            forward = np.array([1., 0.])
        heading = np.column_stack((forward, [-forward[1], forward[0]]))
        velocity = np.zeros(6)
        self.mj.mj_objectVelocity(self.m, self.d, self.mj.mjtObj.mjOBJ_BODY,
                                  self.root, velocity, 1)
        return MotorObservation(
            SCHEMA_VERSION, np.asarray(self.current['observation'], dtype=np.float32),
            np.asarray(self.pre_body['joint_pos'], dtype=np.float32),
            np.asarray(self.pre_body['joint_vel'], dtype=np.float32),
            -rotation[2].copy(), velocity[3:], velocity[:3],
            float(self.pre_body['root_qpos'][2]), self.previous_residual.copy(),
            original.copy(), self.arm_indices.copy(),
            goal_vector(self.current, self.d.qpos[:3], heading),
            self.support_observation(rotation) if hasattr(self, 'support_parts') else None,
        )

    def modify_targets(self, targets):
        self.applied[:] = 0
        self.motor_mode = 'none'
        if self.residual_policy is None:
            return self.scripted_brace_targets(targets)

        original = targets[0].detach().cpu().numpy()
        observation = self.motor_observation(original)
        requested = self.residual_policy(observation)
        if isinstance(requested, RecoveryCommand):
            self.motor_mode = 'recovery'
            result = compose_targets(original, self.body_indices, requested.residual,
                                     self.body_limits, self.body_limited, RECOVERY_CAP_RAD)
        else:
            result = compose_targets(original, self.arm_indices, requested,
                                     self.arm_limits, self.arm_limited)
            if result is not original:
                self.motor_mode = 'brace'
        if result is original:
            return targets
        self.applied[:] = result - original
        return targets.new_tensor(result).unsqueeze(0)

    def scripted_brace_targets(self, targets):
        self.applied[:]=0
        if not self.reflex or self.blend<=0 or not self.sim._has_free_joint: return targets
        direction=self.last_brace_direction
        if np.linalg.norm(direction)<.1: return targets
        t=targets.clone(); original=t[0].detach().cpu().numpy().copy(); q=self.d.qpos[7:7+self.sim._num_actuated_dofs]
        # IK from measured joint configuration; bias only arms, preserve legs and native PD gains/limits.
        lateral=np.array([-direction[1],direction[0]])
        for side,hand,dofs,jids in self.arms:
            goal=self.d.qpos[:3].copy(); goal[:2]+=.42*direction+(.19 if side=='Left' else -.19)*lateral; goal[2]+=.35
            if self.brace_target is not None:
                point=np.asarray(self.brace_target,float); shoulder=self.d.qpos[:3]+np.array([0.,0.,.35]); goal=point+(.14 if side=='Left' else -.14)*np.r_[lateral,0.]
                goal=shoulder+cap(goal-shoulder,.55)
            jac=np.zeros((3,self.m.nv)); self.mj.mj_jacBody(self.m,self.d,jac,None,hand)
            indices=dofs-6; dq=ik_delta(jac[:,dofs],goal-self.d.xpos[hand]); desired=q[indices]+dq
            result=original[indices]+self.blend*np.clip(desired-original[indices],-ARM_CAP_RAD,ARM_CAP_RAD)
            limits=self.m.jnt_range[jids]; limited=self.m.jnt_limited[jids].astype(bool); result[limited]=np.clip(result[limited],limits[limited,0],limits[limited,1]); result=original[indices]+np.clip(result-original[indices],-ARM_CAP_RAD,ARM_CAP_RAD)
            self.applied[indices]=result-original[indices]
            for index,value in zip(indices,result): t[0,int(index)]=float(value)
        return t
    def after(self):
        self.previous_residual[:] = self.applied
        self.total_steps+=1; self.step+=1; self.reflex_frames+=bool(np.any(np.abs(self.applied)>1e-6))
        now=float(self.d.time); self.elapsed+=max(0.,now-self.last_time); self.last_time=now
        events=self.contacts()
        transition = getattr(self.residual_policy, 'after_step', None)
        if transition is not None:
            transition(
                self.reset_count, float(self.d.qpos[2]),
                self.d.qpos[7:7+self.sim._num_actuated_dofs].copy(),
                self.applied.copy(), events,
                before_root=self.pre_body['root_qpos'],
                after_root=self.d.qpos[:7].copy(),
            )
        obs=self.current; height=float(self.d.qpos[2]); self.min_height=height if self.min_height is None else min(self.min_height,height); self.down_frames+=height<.48
        if events and self.first_contact is None: self.first_contact=self.total_steps-1
        if self.first_player_contact is None and any(e["other"]=="player" and e["normal_N"]>1 for e in events): self.first_player_contact=self.total_steps-1
        self.observed.add(obs['state']); self.contact_frames+=bool(events); self.peak=max([self.peak]+[e['normal_N'] for e in events]);
        if obs['state']!=self.last:
            print('[M05.2]',obs['state'],'intent',obs['intent'],'player %.2fm'%obs['distance'],'visible',obs['visible'],'nearest probe %.2fm'%min(obs['ray_distances']),flush=True); self.last=obs['state']
        row=dict(step=self.step,episode=self.episode,sim_time=now,reset_count=self.reset_count,perception=obs,observation_timing='pre_control',pre_body=self.pre_body,reflex_enabled=self.reflex,reflex_blend=self.blend,arm_target_delta=self.applied.tolist(),motor_mode=self.motor_mode,root_qpos=self.d.qpos[:7].tolist(),root_qvel=self.d.qvel[:6].tolist(),joint_pos=self.d.qpos[7:7+self.sim._num_actuated_dofs].tolist(),joint_vel=self.d.qvel[6:6+self.sim._num_actuated_dofs].tolist(),actuator_ctrl=self.d.ctrl.tolist(),player_pos=self.d.qpos[self.qp:self.qp+3].tolist(),player_vel=self.d.qvel[self.qv:self.qv+3].tolist(),contacts=events,player_desired_velocity=self.desired.tolist(),input_count=self.input_count)
        self.stream.write(json.dumps(row,allow_nan=False)+'\n')
        if self.step%30==0:
            self.stream.flush()
            if not self.args.headless: print('[M05 DRIVE] target',self.desired.round(2),'actual',self.d.qvel[self.qv:self.qv+2].round(2),'player',self.d.qpos[self.qp:self.qp+2].round(2),flush=True)
        if self.args.steps and self.total_steps>=self.args.steps: raise Finished()
    def summary(self): return dict(control_steps=self.total_steps,sim_seconds=self.elapsed,episodes=self.episode,states=sorted(self.observed),contact_samples=self.contact_frames,peak_sampled_normal_N=self.peak,reflex_frames=self.reflex_frames,reflex=self.reflex,input_count=self.input_count,input_seen=self.input_seen,reset_count=self.reset_count,down_frames=self.down_frames,min_root_height=self.min_height,initial_root_height=self.initial_height,first_brace_step=self.first_brace,first_external_contact_step=self.first_contact,first_player_contact_step=self.first_player_contact,brace_intent_frames=self.brace_frames,spawn_fallback=self.spawn_fallback,initial_robot=self.initial_robot,initial_player=self.initial_player,initial_scene=getattr(self, 'initial_scene', None))

def install(cls,args,mj,stream,instances,residual_policy=None):
    for name in ('_add_projectile_bodies','_physics_step','_poll_keyboard_events','_apply_simulator_pd_targets','_set_simulator_env_state','_get_simulator_dof_limits_for_verification'):
        if not callable(getattr(cls,name,None)): raise RuntimeError('Incompatible backend: missing '+name)
    add=cls._add_projectile_bodies; physics=cls._physics_step; pd=cls._apply_simulator_pd_targets; reset=cls._set_simulator_env_state; limits=cls._get_simulator_dof_limits_for_verification
    def add_hook(root,*a,**kw): add(root,*a,**kw); add_scene(root)
    def poll_hook(self):
        # Called by the upstream physics step as well; route only once per step.
        if getattr(self,'_m05_poll_done',False): return
        box=getattr(self,'_m05',None); custom=[]
        for key in self._viewer_keyboard.drain_presses():
            if key=='.': self.user_interface.handle_key_press(key)
            elif str(key).upper() in DIRECTIONS or str(key).upper() in ALL_COMMANDS: custom.append(key)
            elif not self._viewer_keyboard.native: self.user_interface.handle_key_press(key)
        if box: box.read_keys(custom,self._viewer_keyboard.native)
        self._m05_poll_done=True
    def step_hook(self,*a,**kw):
        if not hasattr(self,'_m05'):
            self._m05=Sandbox(self,args,mj,stream,residual_policy); instances.append(self._m05)
        box=self._m05
        # Poll before driving; original physics polls again (normally empty).
        self._m05_poll_done=False
        if box.needs_spawn:
            with (self.viewer.lock() if self.viewer is not None else nullcontext()): box.spawn()
        poll_hook(self)
        lock=self.viewer.lock() if self.viewer is not None else nullcontext()
        with lock: box.before()
        try: out=physics(self,*a,**kw)
        finally: self._m05_poll_done=False
        box.after(); return out
    def pd_hook(self,targets,*a,**kw):
        box=getattr(self,'_m05',None)
        return pd(self,box.modify_targets(targets) if box else targets,*a,**kw)
    def reset_hook(self,*a,**kw):
        out=reset(self,*a,**kw)
        box=getattr(self,'_m05',None)
        # Reference episode resets no longer teleport the player or crate.
        # Explicit P is the only post-initialization prop respawn.
        if box and hasattr(box.residual_policy, 'reset'):
            box.residual_policy.reset()
        if box: box.last=''; box.reset_count+=1; box.planner.reset(); box.blend=0.; box.brace_target=None; box.previous_residual[:]=0
        return out
    def limit_hook(self,*a,**kw):
        lo,hi=limits(self,*a,**kw); n=self._num_actuated_dofs; return lo[:n],hi[:n]
    cls._add_projectile_bodies=staticmethod(add_hook); cls._poll_keyboard_events=poll_hook; cls._physics_step=step_hook; cls._apply_simulator_pd_targets=pd_hook; cls._set_simulator_env_state=reset_hook; cls._get_simulator_dof_limits_for_verification=limit_hook

def main(residual_policy=None):
    p=argparse.ArgumentParser(); p.add_argument('--repo',type=Path,default=Path(r'E:\training_resources\repos\ProtoMotions')); p.add_argument('--out',type=Path,default=Path(__file__).parent/'runs'); p.add_argument('--scenario',choices=SCENARIOS,default='manual'); p.add_argument('--reflex',action='store_true'); p.add_argument('--no-reflex',dest='reflex',action='store_false'); p.set_defaults(reflex=False); p.add_argument('--headless',action='store_true'); p.add_argument('--steps',type=int,default=0); p.add_argument('--seed',type=int,default=42); p.add_argument('--forward-axis',choices=['x','y'],default='x')
    p.add_argument('--close-contact', action='store_true')
    p.add_argument('--motion-id', type=int)
    p.add_argument('--motion-phase', type=float)
    args=p.parse_args()
    if (args.motion_id is None) != (args.motion_phase is None):
        p.error('--motion-id and --motion-phase must be used together')
    if args.motion_phase is not None and (not args.headless or not 0 <= args.motion_phase < 1):
        p.error('A controlled phase requires headless mode and a fraction in [0, 1)')
    if args.steps<0 or (args.headless and args.steps==0): p.error('Use positive --steps for headless runs')
    if residual_policy is not None and args.reflex:
        p.error('Choose either the scripted reflex or a residual policy')
    args.repo=args.repo.resolve(); args.out=args.out.resolve(); args.out.mkdir(parents=True,exist_ok=True)
    os.chdir(args.repo); sys.path.insert(0,str(args.repo))
    for filename in (CKPT,MOTION):
        f=Path(filename)
        if not f.is_file() or f.stat().st_size<1024: raise SystemExit('Missing actual asset (or LFS pointer): '+str(f))
    rev=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip()
    if rev!=REV: print('[M05] WARNING: revision differs from inspected commit:',rev,flush=True)
    os.environ['TORCH_COMPILE_DISABLE']='1'; os.environ['TORCHDYNAMO_DISABLE']='1'; os.environ.setdefault('OMP_NUM_THREADS','4'); os.environ.setdefault('MKL_NUM_THREADS','4')
    import mujoco
    import torch
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    from protomotions.simulator.mujoco.simulator import MujocoSimulator
    from protomotions.inference_agent import main as inference
    stamp=time.strftime('%Y%m%d-%H%M%S')+'-'+str(os.getpid()); path=args.out/stamp; path.mkdir(); instances=[]; status='completed'; phase={}
    with (path/'frames.jsonl').open('w',encoding='utf8') as stream:
        install(MujocoSimulator,args,mujoco,stream,instances,residual_policy)
        cli=['--checkpoint',CKPT,'--motion-file',MOTION,'--simulator','mujoco','--num-envs','1']+(['--headless'] if args.headless else [])
        if args.motion_id is not None:
            from protomotions.agents.evaluators.base_evaluator import BaseEvaluator
            from phase_trial import evaluate_trial
            original_evaluation = BaseEvaluator.simple_test_policy
            BaseEvaluator.simple_test_policy = lambda evaluator: evaluate_trial(evaluator, args, phase)
        try: inference(cli)
        except Finished: status='step_limit'
        except TrialTerminated: status='terminal'
        except KeyboardInterrupt: status='interrupted'
        except BaseException: status='error'; raise
        finally:
            if args.motion_id is not None:
                BaseEvaluator.simple_test_policy = original_evaluation
            result=dict(status=status,revision=rev,scenario=args.scenario,initial_reflex=args.reflex,seed=args.seed,reference=phase,instances=[s.summary() for s in instances]); (path/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8'); print('[M05] Logs:',path,flush=True)
if __name__=='__main__': main()
