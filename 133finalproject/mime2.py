'''mime.py

   Atlas mime: feet planted, hands held fixed in the air (like pressing
   on an invisible wall), and the body sways side to side underneath.

   Node:        /mime
   Publish:     /joint_states           sensor_msgs/JointState
   Broadcast:   world -> pelvis TF for the integrated pelvis pose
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

from utils.TransformHelpers     import (
    Rotz, T_from_Rp, Transform_from_T, eR, nz, p_from_T, R_from_T,
)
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
        self.period = 4.0       # seconds per sway
        self.sway   = 0.0      # side-to-side 
        self.dip    = 0.18      # drop at each side 
        self.twist  = 0.08      # hip twist
        self.lam    = 20.0      # IK gain
        self.gamma  = 0.1       # damping 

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
        self.pelvis_p = self.p0.copy()
        self.pelvis_yaw = 0.0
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

    def contact_task(self):
        n = 4 + sum(len(q) for q in self.q.values())
        R = Rotz(self.pelvis_yaw)
        rows = []
        errors = []
        start = 4

        for limb, q in self.q.items():
            p, rotation, Jv, Jw = self.fkin(limb)
            target = self.Tworld[limb]
            offset = R @ p
            end = start + len(q)

            # Columns: pelvis vx, vy, vz, yaw rate, then limb joint rates.
            linear = np.zeros((3, n))
            linear[:, :3] = np.eye(3)
            linear[:, 3] = np.cross(nz(), offset)
            linear[:, start:end] = R @ Jv
            rows.append(linear)
            errors.append(p_from_T(target) - (self.pelvis_p + offset))

            # All four contacts keep their initial world orientation.
            angular = np.zeros((3, n))
            angular[:, 3] = nz()
            angular[:, start:end] = R @ Jw
            rows.append(angular)
            errors.append(eR(R_from_T(target), R @ rotation))

            start = end

        J_contact = np.vstack(rows)
        contact_command = self.lam * np.concatenate(errors)

        # damped inverse like hw7p3
        damping = self.gamma**2 * np.eye(J_contact.shape[0])
        primary = J_contact.T @ np.linalg.solve(
            J_contact @ J_contact.T + damping, contact_command,
        )

        # Use the contact null space for strict priority at the velocity level.
        _, singular_values, Vt = np.linalg.svd(J_contact, full_matrices=True)
        tolerance = (
            np.finfo(float).eps * max(J_contact.shape) * singular_values[0]
        )
        rank = np.count_nonzero(singular_values > tolerance)
        return primary, Vt[rank:].T

    def update(self):
        self.t   += self.dt
        self.now += rclpy.time.Duration(seconds=self.dt)
        t = self.t
        w = 2*pi / self.period

        # The sway is a soft reference for the pelvis.
        desired_p = self.p0 + np.array([
            0.0,
            self.sway * sin(w*t),
            -0.5 * self.dip * (1 - cos(2*w*t)),
        ])
        desired_v = np.array([
            0.0,
            self.sway * w * cos(w*t),
            -self.dip * w * sin(2*w*t),
        ])
        desired_yaw = self.twist * sin(w*t)
        desired_yaw_rate = self.twist * w * cos(w*t)
        pelvis_command = np.r_[
            desired_v + self.lam * (desired_p - self.pelvis_p),
            desired_yaw_rate + self.lam * (desired_yaw - self.pelvis_yaw),
        ]

        primary, Z = self.contact_task()
        A = Z[:4, :]
        damping = self.gamma**2 * np.eye(4)
        remaining_command = pelvis_command - primary[:4]
        coefficients = A.T @ np.linalg.solve(A @ A.T + damping, remaining_command)
        secondary = Z @ coefficients
        step = self.dt * (primary + secondary)

        self.pelvis_p += step[:3]
        self.pelvis_yaw += step[3]
        start = 4
        for limb, q in self.q.items():
            end = start + len(q)
            self.q[limb] = q + step[start:end]
            start = end

        # Publish joints
        header = Header(stamp=self.now.to_msg(), frame_id='world')
        names  = BACK + ['neck_ry'] + LEG['l'] + LEG['r'] + ARM['l'] + ARM['r']
        pos    = [0.0]*4 + [float(x) for limb in ['lleg', 'rleg', 'larm', 'rarm'] for x in self.q[limb]]
        self.pubjoint.publish(JointState(header=header, name=names, position=pos))

        # Publish the integrated pelvis pose for these joint angles.
        Tpelvis = T_from_Rp(Rotz(self.pelvis_yaw), self.pelvis_p)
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
