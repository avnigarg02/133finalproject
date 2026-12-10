'''squat.py
'''

import rclpy
import numpy as np
import tf2_ros

from asyncio            import Future
from rclpy.node         import Node
from geometry_msgs.msg  import TransformStamped
from sensor_msgs.msg    import JointState
from std_msgs.msg       import Header

from utils.TransformHelpers     import *
from hw5code.KinematicChain     import KinematicChain


ALLJOINTS = [
    'back_bkx', 'back_bky', 'back_bkz', 'neck_ry',
    'l_arm_elx', 'l_arm_ely', 'l_arm_shx', 'l_arm_shz',
    'l_arm_wrx', 'l_arm_wry', 'l_arm_wry2',
    'r_arm_elx', 'r_arm_ely', 'r_arm_shx', 'r_arm_shz',
    'r_arm_wrx', 'r_arm_wry', 'r_arm_wry2',
    'l_leg_hpz', 'l_leg_hpx', 'l_leg_hpy', 'l_leg_kny', 'l_leg_aky', 'l_leg_akx',
    'r_leg_hpz', 'r_leg_hpx', 'r_leg_hpy', 'r_leg_kny', 'r_leg_aky', 'r_leg_akx',
]

BACK = ['back_bkz', 'back_bky', 'back_bkx']
def legjoints(s): return [f'{s}_leg_{j}' for j in ['hpz', 'hpx', 'hpy', 'kny', 'aky', 'akx']]
def armjoints(s): return [f'{s}_arm_{j}' for j in ['shz', 'shx', 'ely', 'elx', 'wry', 'wrx', 'wry2']]

PIECES = {
    'lleg': ('l_foot', legjoints('l')),
    'rleg': ('r_foot', legjoints('r')),
    'larm': ('l_hand', BACK + armjoints('l')),
    'rarm': ('r_hand', BACK + armjoints('r')),
}

Q0 = np.zeros(len(ALLJOINTS))
QARM = np.array([-0.9, -0.1, 1.0, 1.7, -0.2, -1.1, -0.9])
for (s, sign) in [('l', np.ones(7)), ('r', np.array([-1, -1, 1, -1, 1, -1, 1]))]:
    Q0[[ALLJOINTS.index(n) for n in legjoints(s)]] = [0.0, 0.0, -0.3, 0.6, -0.3, 0.0]
    Q0[[ALLJOINTS.index(n) for n in armjoints(s)]] = QARM * sign


def dinv(J, gamma):
    return J.T @ np.linalg.inv(J @ J.T + gamma**2 * np.eye(len(J)))

def nullspace(J):
    return np.eye(J.shape[1]) - np.linalg.pinv(J, rcond=1e-4) @ J


class SquatNode(Node):
    def __init__(self, name, future):
        super().__init__(name)
        self.future = future

        # Hand path: (side, up) stops in units of amp, pause then slide.
        self.stops = [(0, 0), (0, 1), (0, 0), (0, -1), (0, 0), (1, 0), (0, 0), (-1, 0)]
        self.amp   = 0.25       # m
        self.hold  = 0.4        # s
        self.move  = 1.0        # s

        self.lam   = 20.0       # task gain
        self.lams  = 2.0        # posture gain
        self.gamma = 0.1        # damping

        self.chains = {k: KinematicChain(self, 'pelvis', tip, names)
                       for (k, (tip, names)) in PIECES.items()}
        self.cols   = {k: [ALLJOINTS.index(n) for n in names]
                       for (k, (_, names)) in PIECES.items()}
        self.q = Q0.copy()

        # Anchor: the left foot is FIXED in the world, on the ground under
        # an upright pelvis.
        (pL, RL, _, _) = self.fkin('lleg', self.q)
        self.T_world_foot = T_from_Rp(RL, np.array([pL[0], pL[1], 0.0]))

        # Start poses: right-foot target and the hand-path centers.
        self.T0 = {}
        for k in ['rleg', 'larm', 'rarm']:
            (p, R, _) = self.chain(k, self.q)
            self.T0[k] = (p, R)

        # Publishers.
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

    def fkin(self, k, q):
        return self.chains[k].fkin(q[self.cols[k]])

    def pelvis(self, q):
        (pL, RL, JvL, JwL) = self.fkin('lleg', q)
        RP = R_from_T(self.T_world_foot) @ RL.T
        pP = p_from_T(self.T_world_foot) - RP @ pL
        return (pP, RP, pL, JvL, JwL)

    def chain(self, k, q):
        (pP, RP, pL, JvL, JwL) = self.pelvis(q)
        (p, R, Jv, Jw) = self.fkin(k, q)

        J = np.zeros((6, len(q)))
        J[:3, self.cols['lleg']] = RP @ (-JvL - np.cross(JwL.T, p - pL).T)
        J[3:, self.cols['lleg']] = -RP @ JwL
        J[:3, self.cols[k]] = RP @ Jv
        J[3:, self.cols[k]] = RP @ Jw
        return (pP + RP @ p, RP @ R, J)

    def hand_offset(self, t):
        seg = self.hold + self.move
        k = int(t // seg)
        a = np.array(self.stops[k % len(self.stops)], dtype=float)
        b = np.array(self.stops[(k+1) % len(self.stops)], dtype=float)
        x = max(0.0, (t - k*seg - self.hold) / self.move)
        s    = 10*x**3 - 15*x**4 + 6*x**5
        sdot = (30*x**2 - 60*x**3 + 30*x**4) / self.move
        return (self.amp * np.r_[0, a + s*(b - a)], self.amp * np.r_[0, sdot*(b - a)])

    def task(self, k, q, offset, vd):
        (p, R, J) = self.chain(k, q)
        (p0, R0) = self.T0[k]
        return (J, np.r_[vd + self.lam * ep(p0 + offset, p), self.lam * eR(R0, R)])

    def update(self):
        self.t   += self.dt
        self.now += rclpy.time.Duration(seconds=self.dt)
        q = self.q

        (dp, dv) = self.hand_offset(self.t)
        (J1, x1) = self.task('rleg', q, np.zeros(3), np.zeros(3))
        (Jl, xl) = self.task('larm', q, dp, dv)
        (Jr, xr) = self.task('rarm', q, dp, dv)
        (J2, x2) = (np.vstack((Jl, Jr)), np.r_[xl, xr])

        qdot  = dinv(J1, self.gamma) @ x1
        qdot += dinv(J2 @ nullspace(J1), self.gamma) @ (x2 - J2 @ qdot)
        qdot += nullspace(np.vstack((J1, J2))) @ (self.lams * (Q0 - q))
        self.q = q + self.dt * qdot

        header = Header(stamp=self.now.to_msg(), frame_id='world')
        self.pubjoint.publish(JointState(
            header=header, name=ALLJOINTS,
            position=self.q.tolist(), velocity=qdot.tolist()))

        (pP, RP, _, _, _) = self.pelvis(self.q)
        self.tfbroad.sendTransform(TransformStamped(
            header=header, child_frame_id='pelvis',
            transform=Transform_from_T(T_from_Rp(RP, pP))))


def main(args=None):
    rclpy.init(args=args)
    future = Future()
    node = SquatNode('squat', future)
    rclpy.spin_until_future_complete(node, future)
    node.get_logger().info("Stopping: " +
                           (future.result() if future.done() else "Interrupted"))
    node.shutdown()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
