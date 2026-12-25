"""MuJoCo version of exc_mpc's A1 Gym environment. SI units throughout."""
from functools import lru_cache
from math import atan2, cos, sin, hypot
from pathlib import Path
import xml.etree.ElementTree as ET

import gymnasium as gym
import mujoco as mj
import numpy as np

from .gait import GaitController
from .mpc import ConvexMPC

LEGS = ('FR', 'FL', 'RR', 'RL')
PHYSICS_DT, REPEAT = .001, 5
DT = PHYSICS_DT * REPEAT
HOME = np.tile([0., .9, -1.8], 4)
KD = np.tile([1., 2., 2.], 4)
HIP = np.array([[x,y,0.] for x in (.183,-.183) for y in (-.047,.047)])
OFFSET = np.array([-.08505, .08505, -.08505, .08505])


@lru_cache(maxsize=1)
def make_model():
    """Keep the original MJCF intact. Replace position servos in memory."""
    root = ET.parse(Path(__file__).with_name('a1.xml')).getroot()
    world = root.find('worldbody')
    root.remove(root.find('asset'))
    for parent in root.iter():
        for node in list(parent):
            if node.get('class') == 'visual':
                parent.remove(node)
    ET.SubElement(world, 'geom', name='ground', type='plane', size='0 0 .1',
                  rgba='.38 .52 .48 1', friction='2 .005 .0001')
    ET.SubElement(world, 'light', pos='0 0 3', dir='0 0 -1', directional='true')
    motors = root.find('actuator')
    motors.clear()
    for leg in LEGS:
        foot = world.find(f".//body[@name='{leg}_calf']/geom[@class='foot']")
        foot.set('name', leg+'_foot')
        for part in ('hip','thigh','calf'):
            name = leg+'_'+part
            ET.SubElement(motors, 'motor', name=name, joint=name+'_joint',
                          ctrlrange='-33.5 33.5', forcerange='-33.5 33.5')
    root.find('keyframe/key').attrib.pop('ctrl')
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    m.opt.timestep = PHYSICS_DT
    m.opt.gravity[2] = -10.
    m.opt.cone = mj.mjtCone.mjCONE_PYRAMIDAL
    # Bullet disables built-in velocity servos. Avoid a second derivative gain.
    m.dof_damping[6:] = 0
    m.dof_frictionloss[6:] = 0
    if (m.nq, m.nv, m.nu) != (19,18,12):
        raise ValueError('Unexpected A1 model')
    np.testing.assert_array_equal(m.jnt_qposadr[m.actuator_trnid[:,0]], np.arange(7,19))
    return m


def inverse_kinematics(feet):
    """A1 3-DOF legs. Project unreachable targets onto the reachable workspace."""
    x,y,z = (feet-HIP).T
    down = np.sqrt(np.maximum(y*y+z*z-OFFSET*OFFSET, 1.e-12))
    abduction = np.arctan2(y,-z) - np.arctan2(OFFSET,down)
    knee = -np.arccos(np.clip((x*x+down*down-.08)/.08,-1.,1.))
    thigh = np.arctan2(-x,down) - .5*knee
    return np.column_stack((abduction, thigh, knee)).reshape(12)


def original_reward(velocity, rotation, action, fell, speed=3.6):
    vx,vy,vz = velocity
    c = 1.+abs(vx-speed)
    forward = (vx-.5*(abs(vy)+abs(vz)))/(10*c)
    shake = -.5*abs(rotation[2,0]+rotation[2,1])
    return float(forward + shake + (-10. if fell else .5) - 10.*(action@action))


class A1Env(gym.Env):
    """Original action convention: radians in swing, N·m in stance."""
    metadata = {'render_modes':['rgb_array'], 'render_fps':100}

    def __init__(self, speed=3.6, render_mode=None, legacy_terminal=True):
        self.speed = float(speed)
        self.legacy_terminal = legacy_terminal
        self.render_mode, self.renderer = render_mode, None
        self.m = make_model()
        self.d = mj.MjData(self.m)
        self.foot_ids = np.array([self.m.geom(leg+'_foot').id for leg in LEGS])
        self.ground = self.m.geom('ground').id
        self.jac = np.zeros((3, self.m.nv))
        self.gait = GaitController()
        self.observation_space = gym.spaces.Box(-20.,20.,(37,),np.float32)
        self.action_space = gym.spaces.Box(-.3,.3,(12,),np.float32)

    @property
    def rotation(self):
        return self.d.body('trunk').xmat.reshape(3,3)

    def feet_local(self):
        return (self.d.geom_xpos[self.foot_ids]-self.d.qpos[:3]) @ self.rotation

    def contacts(self):
        pairs = self.d.contact.geom
        ids = pairs[pairs[:,0]==self.ground,1].tolist()
        ids.extend(pairs[pairs[:,1]==self.ground,0].tolist())
        return np.array([i in ids for i in self.foot_ids])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        d = self.d
        self.mpc = ConvexMPC(legacy_terminal=self.legacy_terminal)
        mj.mj_resetDataKeyframe(self.m, d, self.m.key('home').id)
        d.qpos[2] = .28 + self.np_random.uniform(0., .05)
        # Match SimpleRobot._SettleDownForReset. The gait clock starts afterwards.
        for _ in range(500):
            d.ctrl[:] = 100.*(HOME-d.qpos[7:]) - KD*d.qvel[6:]
            mj.mj_step(self.m,d)
        d.time = 0.
        self.count = 0
        mj.mj_forward(self.m,d)
        self.gait.reset(self.feet_local())
        return self._plan(), self._info(False)

    def _plan(self):
        d, rot = self.d, self.rotation
        p,v = d.qpos, d.qvel
        feet = self.feet_local()
        self.touching = self.contacts()
        stance, targets, estimated = self.gait.update(
            self.count*DT, feet, self.touching, rot.T@v[:3], self.speed,
            yaw_rate=v[5], body_to_world=rot)
        yaw = atan2(rot[1,0],rot[0,0])
        roll = atan2(rot[2,1],rot[2,2])
        pitch = atan2(-rot[2,0],hypot(rot[2,1],rot[2,2]))
        c,s = cos(yaw),sin(yaw)
        heading = np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        level = heading.T @ rot
        arms = feet @ level.T
        height = abs(arms[stance,2].mean()) if stance.any() else p[2]
        forces = self.mpc.solve([roll,pitch,0.], level@v[3:6], level@estimated,
                                height, arms, stance, self.speed)
        forces[self.gait.lost_contact | self.gait.no_swing_target] = 0.
        # A previously uncommanded leg with early contact has zero base torque.
        self.torque_mode = np.repeat(stance | self.gait.no_swing_target, 3)
        self.base = inverse_kinematics(targets)
        for i in range(4):
            sl = slice(i*3,i*3+3)
            if self.torque_mode[3*i]:
                mj.mj_jacGeom(self.m, d, self.jac, None, int(self.foot_ids[i]))
                self.base[sl] = -self.jac[:,6:][:,sl].T @ (heading @ forces[i])
        # Preserve the old world-frame observations and Bullet's xyzw quaternion.
        obs = np.concatenate((self.torque_mode,self.base,p[:3],v[:3],p[4:7],p[3:4],rot@v[3:6]))
        if not np.isfinite(obs).all():
            raise FloatingPointError('Nonfinite MPC observation')
        return np.clip(obs,-20.,20.).astype(np.float32)

    def _info(self, fell):
        return dict(vx=float(self.d.qvel[0]), height=float(self.d.qpos[2]),
                    fell=bool(fell), sim_time=self.count*DT,
                    support=int(self.touching.sum()), qp_retries=self.mpc.retries)

    def step(self, action):
        a = np.asarray(action,dtype=float)
        if a.shape != (12,) or not np.isfinite(a).all():
            raise ValueError('Expected 12 finite residuals')
        a = np.clip(a,-.3,.3)
        cmd = self.base + a
        d = self.d
        for _ in range(REPEAT):
            pd = 100.*(cmd-d.qpos[7:]) - KD*d.qvel[6:]
            d.ctrl[:] = np.where(self.torque_mode,cmd,pd)
            mj.mj_step(self.m,d)
        # In the original code the counter was tested before increment.
        timeout = self.count > 2500
        self.count += 1
        mj.mj_forward(self.m,d)
        fell = bool(d.qpos[2] < .15 or d.qpos[2] > .8)
        reward = original_reward(d.qvel[:3],self.rotation,a,fell,self.speed)
        return self._plan(), reward, fell, timeout and not fell, self._info(fell)

    def render(self):
        if self.render_mode != 'rgb_array':
            return None
        if self.renderer is None:
            self.renderer = mj.Renderer(self.m,height=360,width=480)
            self.cam = mj.MjvCamera()
            mj.mjv_defaultFreeCamera(self.m,self.cam)
            self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.15, 110., -19.
        self.cam.lookat[:] = self.d.qpos[:3]
        self.renderer.update_scene(self.d, camera=self.cam)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
