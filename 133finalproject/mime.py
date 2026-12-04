'''mime.py

   Atlas mime: feet planted, hands held fixed in the air (like pressing
   on an invisible wall), and the body sways side to side underneath.

   Node:        /mime
   Publish:     /joint_states           sensor_msgs/JointState
   Broadcast:   world -> pelvis TF (computed from the fixed left foot)
'''

import rclpy
import numpy as np
import tf2_ros

from math               import pi, cos, sin
from asyncio            import Future
from rclpy.node         import Node
from geometry_msgs.msg  import TransformStamped
from sensor_msgs.msg    import JointState
from std_msgs.msg       import Header

from utils.TransformHelpers     import *
from hw5code.KinematicChain     import KinematicChain


# Joint names in chain order (pelvis outward).
BACK = ['back_bkz', 'back_bky', 'back_bkx']
LEG  = {s: [f'{s}_leg_{j}' for j in ['hpz', 'hpx', 'hpy', 'kny', 'aky', 'akx']] for s in 'lr'}
ARM  = {s: [f'{s}_arm_{j}' for j in ['shz', 'shx', 'ely', 'elx', 'wry', 'wrx', 'wry2']] for s in 'lr'}

# Starting positions.  The right arm mirrors the left (x/z joints flip sign).
QLEG0 = np.array([0.0, 0.0, -0.3, 0.6, -0.3, 0.0])
QARM0 = {'l': np.array([-0.9, -0.1, 1.0, 1.7, -0.2, -1.1, -0.9])}
QARM0['r'] = QARM0['l'] * np.array([-1, -1, 1, -1, 1, -1, 1])


class MimeNode(Node):
    def __init__(self, name, future):
        super().__init__(name)
        self.future = future

        # Motion parameters.
        self.period = 5.0       # seconds per sway
        self.sway   = 0.00     # side-to-side (m); more is out of reach
        self.dip    = 0.30      # drop at each side
        self.twist  = 0.08      # hip twist
        self.lam    = 20.0      # IK gain
        self.gamma  = 0.30      
        self.lams   = 5.0       # secondary posture gain

        # Chains: pelvis -> each foot and each hand (back joints held at 0).
        self.chain = {}
        self.q     = {}
        for s in 'lr':
            self.chain[s+'leg'] = KinematicChain(self, 'pelvis', f'{s}_foot', LEG[s])
            self.chain[s+'arm'] = KinematicChain(self, 'pelvis', f'{s}_hand', BACK + ARM[s])
            self.q[s+'leg'] = QLEG0.copy()
            self.q[s+'arm'] = QARM0[s].copy()

        # Pelvis starts high enough that the feet are on the floor.
        (pfoot, _, _, _) = self.chain['lleg'].fkin(QLEG0)
        self.p0 = np.array([0.0, 0.0, -pfoot[2]])

        # fixed world poses of both feet and both hands.
        self.Tworld = {}
        for limb in self.q:
            (p, R, _, _) = self.fkin(limb)
            self.Tworld[limb] = T_from_Rp(R, self.p0 + p)

        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.tfbroad  = tf2_ros.TransformBroadcaster(self)

        self.get_logger().info("Waiting for a /joint_states subscriber...")
        while not self.count_subscribers('/joint_states'):
            pass

        self.dt    = 0.01
        self.t     = -self.dt
        self.now   = self.get_clock().now()
        self.timer = self.create_timer(self.dt, self.update)

    def shutdown(self):
        self.timer.destroy()
        self.destroy_node()

    def fkin(self, limb):
        if 'leg' in limb:
            return self.chain[limb].fkin(self.q[limb])
        (p, R, Jv, Jw) = self.chain[limb].fkin(np.concatenate((np.zeros(3), self.q[limb])))
        return (p, R, Jv[:, 3:], Jw[:, 3:])

    def update(self):
        self.t   += self.dt
        self.now += rclpy.time.Duration(seconds=self.dt)
        t = self.t
        w = 2*pi / self.period

        # Desired pelvis pose and velocity.
        pP = self.p0 + np.array([0.0, self.sway*sin(w*t), -self.dip*0.5*(1 - cos(2*w*t))])
        vP = np.array([0.0, self.sway*w*cos(w*t), -self.dip*w*sin(2*w*t)])
        RP = Rotz(self.twist*sin(w*t))
        wP = nz() * self.twist*w*cos(w*t)

        # IK for each limb: its fixed world pose
        for limb in self.q:
            pw = p_from_T(self.Tworld[limb])
            pd = RP.T @ (pw - pP)
            Rd = RP.T @ R_from_T(self.Tworld[limb])
            vd = RP.T @ (-vP - np.cross(wP, pw - pP))
            wd = RP.T @ (-wP)

            (p, R, Jv, Jw) = self.fkin(limb)
            J  = np.vstack((Jv, Jw))
            xr = np.concatenate((vd + self.lam*ep(pd, p), wd + self.lam*eR(Rd, R)))

            # Damped pinv
            n     = len(self.q[limb])
            Jdinv = J.T @ np.linalg.inv(J @ J.T + self.gamma**2 * np.eye(6))
            q0    = QLEG0 if 'leg' in limb else QARM0[limb[0]]
            qdots = self.lams * (q0 - self.q[limb])
            qdot  = Jdinv @ xr + (np.eye(n) - Jdinv @ J) @ qdots
            self.q[limb] = self.q[limb] + self.dt * qdot

            # Damped Newton-Raphson: pull the limb onto its fixed pose.
            for _ in range(10):
                (p, R, Jv, Jw) = self.fkin(limb)
                e = np.concatenate((ep(pd, p), eR(Rd, R)))
                if np.linalg.norm(e) < 1e-6:
                    break
                J = np.vstack((Jv, Jw))
                self.q[limb] = self.q[limb] + J.T @ np.linalg.solve(J @ J.T + self.gamma**2 * np.eye(6), e)

        # Publish joints
        header = Header(stamp=self.now.to_msg(), frame_id='world')
        names  = BACK + ['neck_ry'] + LEG['l'] + LEG['r'] + ARM['l'] + ARM['r']
        pos    = [0.0]*4 + [float(x) for limb in ['lleg', 'rleg', 'larm', 'rarm'] for x in self.q[limb]]
        self.pubjoint.publish(JointState(header=header, name=names, position=pos))

        # Pelvis placed FROM THE FIXED LEFT FOOT.
        (p, R, _, _) = self.fkin('lleg')
        Tpelvis = self.Tworld['lleg'] @ np.linalg.inv(T_from_Rp(R, p))
        self.tfbroad.sendTransform(TransformStamped(
            header=header, child_frame_id='pelvis', transform=Transform_from_T(Tpelvis)))


def main(args=None):
    rclpy.init(args=args)
    future = Future()
    node = MimeNode('mime', future)
    rclpy.spin_until_future_complete(node, future)
    node.shutdown()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
