'''squat.py
'''

import rclpy
import numpy as np
import tf2_ros

from asyncio            import Future
from rclpy.node         import Node
from geometry_msgs.msg  import TransformStamped
from sensor_msgs.msg    import JointState
from std_msgs.msg       import Float64, Header

from utils.TransformHelpers     import *
from utils.TrajectoryUtils      import goto

if __package__:
    from .KinematicChain import KinematicChain
else:
    from KinematicChain import KinematicChain


# all the joints, not in the correct order
ALLJOINTS = [
    'back_bkx', 'back_bky', 'back_bkz', 'neck_ry',
    'l_arm_elx', 'l_arm_ely', 'l_arm_shx', 'l_arm_shz',
    'l_arm_wrx', 'l_arm_wry', 'l_arm_wry2',
    'r_arm_elx', 'r_arm_ely', 'r_arm_shx', 'r_arm_shz',
    'r_arm_wrx', 'r_arm_wry', 'r_arm_wry2',
    'l_leg_hpz', 'l_leg_hpx', 'l_leg_hpy', 'l_leg_kny', 'l_leg_aky', 'l_leg_akx',
    'r_leg_hpz', 'r_leg_hpx', 'r_leg_hpy', 'r_leg_kny', 'r_leg_aky', 'r_leg_akx',
]

# joints in the corret order for each chain from pelvis (back joins pelvis to arms)
BACK = ['back_bkz', 'back_bky', 'back_bkx']
def legjoints(s): 
    return [f'{s}_leg_{j}' for j in ['hpz', 'hpx', 'hpy', 'kny', 'aky', 'akx']]
def armjoints(s): 
    return [f'{s}_arm_{j}' for j in ['shz', 'shx', 'ely', 'elx', 'wry', 'wrx', 'wry2']]

PIECES = {
    'lleg': ('l_foot', legjoints('l')),
    'rleg': ('r_foot', legjoints('r')),
    # The Atlas URDF attaches the visible hand meshes to the forearm links.
    'larm': ('l_lfarm', BACK + armjoints('l')[:-1]),
    'rarm': ('r_lfarm', BACK + armjoints('r')[:-1]),
}

# set the starting joint position, arms are mirrored, legs are slightly bent
Q0 = np.zeros(len(ALLJOINTS))
QARM = np.array([-0.9, -0.1, 1.0, 1.7, -0.2, -1.1, -0.9])
for (s, sign) in [('l', np.ones(7)), ('r', np.array([-1, -1, 1, -1, 1, -1, 1]))]:
    Q0[[ALLJOINTS.index(n) for n in legjoints(s)]] = [0.0, 0.0, -0.3, 0.6, -0.3, 0.0]
    Q0[[ALLJOINTS.index(n) for n in armjoints(s)]] = QARM * sign

# Mime path. Each waypoint: (offset from the hand's start in m as (forward, outward, up),
# which wall the palm is pressed on). 
SIDE, UP, DOWN = 0.25, 0.30, 0.25
PATH = [((0, 0,    0),     'front'),    # start, on the front wall
        ((0, SIDE, 0),     'side'),     # slide out to the side wall
        ((0, SIDE, -DOWN), 'side'),     # slide down the side wall
        ((0, 0,    0),     'front'),    # back to start
        ((0, 0,    UP),    'front'),    # reach up the front wall
        ((0, 0,    -DOWN), 'front'),    # reach down the front wall
        ((0, 0,    0),     'front')]    # back to start


# damped psuedo-inverse to prevent singularities given damping constant gamma
def dinv(J, gamma):
    return J.T @ np.linalg.inv(J @ J.T + gamma**2 * np.eye(len(J)))

# projector onto the nullspace of J, joint motions that don't move J's task
def nullspace(J):
    return np.eye(J.shape[1]) - np.linalg.pinv(J, rcond=1e-4) @ J


class SquatNode(Node):
    # Initialization.
    def __init__(self, name, future):
        # Initialize the node and store the future object (to end).
        super().__init__(name)
        self.future = future

        ##############################################################

        self.move_time = 1.0  # seconds per move between waypoints
        self.lam = 10.0       # task gain
        self.gamma = 0.1      # damping constant

        # make four chains from pelvis to each foot and hand
        self.chains = {k: KinematicChain(self, 'pelvis', tip, names)
                       for (k, (tip, names)) in PIECES.items()}
        # select the relevant columns of the full 30-joint vector for each chain
        self.cols   = {k: [ALLJOINTS.index(n) for n in names]
                       for (k, (_, names)) in PIECES.items()}

        # make the blank full sized 3x30 Jacobian to copy into for each chain
        self.Jblank = np.zeros((3, len(ALLJOINTS)))

        self.q = Q0.copy()

        # Anchor: the left foot is FIXED in the world
        # p_p2lf is left foot relative to pelvis
        # set z = 0 to get left foot relative to world frame
        (p_p2lf, R_p2lf, _, _) = self.fkin('lleg', self.q)
        self.T_w2lf = T_from_Rp(R_p2lf, np.array([p_p2lf[0], p_p2lf[1], 0.0]))

        # Start poses: fixed right-foot target and initial hand poses.
        self.T0 = {}
        for k in ['rleg', 'larm', 'rarm']:
            (p, R, _) = self.chain(k, self.q)
            self.T0[k] = (p, R)

        # Turn PATH into world (position, orientation) waypoints for each
        # hand. 
        self.waypoints = {}
        for (k, s) in (('larm', 1), ('rarm', -1)):
            (p0, R0) = self.T0[k]
            y = s * nx()                        # palm normal, pointing into the front wall
            z = R0[:, 2] * [0, 1, 1]            # hand's z axis, flattened onto the wall
            z /= np.linalg.norm(z)
            Rfront = np.column_stack((cross(y, z), y, z))
            R = {'front': Rfront, 'side': Rotz(s * np.radians(85)) @ Rfront}
            self.waypoints[k] = [(p0 + np.multiply(d, [1, s, 1]), R[wall]) for (d, wall) in PATH]

        # One loop = left hand's turn, then right hand's turn.
        self.period = 2 * (len(PATH) - 1) * self.move_time

        ##############################################################
        # Setup the logistics of the node:
        # Add publishers to send the joint commands
        # add a TF broadcaster, so the desired pose appears in RVIZ.
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pubcond  = self.create_publisher(Float64, '/condition', 10)
        self.tfbroad  = tf2_ros.TransformBroadcaster(self)

        # Wait for a connection to happen.  This isn't necessary, but
        # means we don't start until the rest of the system is ready.
        self.get_logger().info("Waiting for a /joint_states subscriber...")
        while(not self.count_subscribers('/joint_states')):
            pass

        # Set up the timer to update at 100Hz, with (t=0) occuring in
        # the first update cycle (dt) from now.
        self.dt    = 0.01                       # 100Hz.
        self.t     = -self.dt                   # Seconds since start
        self.now   = self.get_clock().now()     # ROS time since 1970
        self.timer = self.create_timer(self.dt, self.update)
        self.get_logger().info("Running with dt of %f seconds (%fHz)" %
                               (self.dt, 1/self.dt))

    # Shutdown
    def shutdown(self):
        # Destroy the timer, then shut down the node.
        self.timer.destroy()
        self.destroy_node()

    def fkin(self, k, q):
        # return the forward kinematics of chain k given the full joint vector q
        # selects the relevant columns of q for the chain and calls the chain's fkin
        # relative to the pelvis frame
        p, R, Jv, Jw = self.chains[k].fkin(q[self.cols[k]])
        if k in ('larm', 'rarm'):
            # Approximate the contact point at the center of the mesh's end face.
            contact = R[:, 1] * (0.095 if k == 'larm' else -0.095)
            p = p + contact
            Jv = Jv - crossmat(contact) @ Jw
        return p, R, Jv, Jw

    def pelvis(self, q):
        # find the pelvis position in world frame 
        (p_p2lf, R_p2lf, Jv_p2lf, Jw_p2lf) = self.fkin('lleg', q)
        R_w2p = R_from_T(self.T_w2lf) @ R_p2lf.T
        p_w2p = p_from_T(self.T_w2lf) - R_w2p @ p_p2lf
        return (p_w2p, R_w2p, p_p2lf, Jv_p2lf, Jw_p2lf)

    def expand(self, k, Jbar):
        # place chain k's abbreviated 3 x Nchain Jacobian into the full
        # 3 x 30 Jacobian, zeros for joints not in the chain
        J = self.Jblank.copy()
        J[:, self.cols[k]] = Jbar
        return J

    def chain(self, k, q):
        # find the position of the tip of chain k (referred to as e) in world frame
        # individual chains, both from the pelvis
        (p_p2lf, R_p2lf, Jv_p2lf, Jw_p2lf) = self.fkin('lleg', q)
        (p_p2e, R_p2e, Jv_p2e, Jw_p2e) = self.fkin(k, q)

        # Expand the Jacobians to the full 30-joint vector
        Jv_p2lf = self.expand('lleg', Jv_p2lf)
        Jw_p2lf = self.expand('lleg', Jw_p2lf)
        Jv_p2e  = self.expand(k, Jv_p2e)
        Jw_p2e  = self.expand(k, Jw_p2e)

        # Combine pelvis->lfoot and pelvis->e into lfoot->e
        p_lf2e  = R_p2lf.T @ (p_p2e - p_p2lf)
        R_lf2e  = R_p2lf.T @ R_p2e
        Jv_lf2e = R_p2lf.T @ (Jv_p2e - Jv_p2lf + crossmat(p_p2e - p_p2lf) @ Jw_p2lf)
        Jw_lf2e = R_p2lf.T @ (Jw_p2e - Jw_p2lf)

        # the left foot is fixed in world, so world->e = world->lfoot * lfoot->e
        R_w2lf = R_from_T(self.T_w2lf)
        p_w2lf = p_from_T(self.T_w2lf)
        J = np.vstack((R_w2lf @ Jv_lf2e, R_w2lf @ Jw_lf2e))
        return (p_w2lf + R_w2lf @ p_lf2e, R_w2lf @ R_lf2e, J)

    def hand_path(self, k, t):
        # Desired (p, v, R, w) of hand k at time t.  The left hand moves in
        # the first half of each loop, the right in the second; otherwise
        # the hand holds at its start.
        T = self.move_time
        n = len(PATH) - 1
        t = t % self.period - (self.period/2 if k == 'rarm' else 0)
        t = min(max(t, 0.0), n*T)
        i = min(int(t // T), n-1)               # which move we're in
        ((p0, R0), (p1, R1)) = self.waypoints[k][i:i+2]
        (p, v)    = goto(t - i*T, T, p0, p1)
        (s, sdot) = goto(t - i*T, T, 0.0, 1.0)
        return (p, v, Rinter(R0, R1, s), winter(R0, R1, sdot))

    def task(self, k, q, pd, vd, Rd, wd):
        # reference velocity = desired velocity + lam * error (to last target)
        (p, R, J) = self.chain(k, q)
        return (J, np.r_[vd + self.lam * ep(pd, p), wd + self.lam * eR(Rd, R)])

    def update(self):
        # Increment time. We do so explicitly to avoid system jitter.
        self.t   = self.t   + self.dt
        self.now = self.now + rclpy.time.Duration(seconds=self.dt)
        q = self.q

        # Tasks: right foot holds still (left is the fixed root), hands follow their paths.
        (pfoot, Rfoot) = self.T0['rleg']
        (_, left_v, _, left_w)   = self.hand_path('larm', self.t)
        (_, right_v, _, right_w) = self.hand_path('rarm', self.t)
        (left_last, _, left_Rlast, _)   = self.hand_path('larm', self.t - self.dt)
        (right_last, _, right_Rlast, _) = self.hand_path('rarm', self.t - self.dt)

        (J1, x1) = self.task('rleg', q, pfoot, np.zeros(3), Rfoot, np.zeros(3))
        (Jl, xl) = self.task('larm', q, left_last, left_v, left_Rlast, left_w)
        (Jr, xr) = self.task('rarm', q, right_last, right_v, right_Rlast, right_w)
        (J2, x2) = (np.vstack((Jl, Jr)), np.r_[xl, xr])

        # Solve by priority:
        # primary: feet stay planted. (right foot is the only one that moves, left is the root)
        # secondary: hands, using only motion that doesn't move the feet
        qdot  = dinv(J1, self.gamma) @ x1
        qdot += dinv(J2 @ nullspace(J1), self.gamma) @ (x2 - J2 @ qdot)
        self.q = q + self.dt * qdot

        # scale the linear rows of each six-row task by 1/L.
        L = 0.4  # characteristic length in meters
        row_scale = np.tile([1/L, 1/L, 1/L, 1, 1, 1], 3)
        Jbar = row_scale[:, None] * np.vstack((J1, J2))
        self.pubcond.publish(Float64(data=float(np.linalg.cond(Jbar))))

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
