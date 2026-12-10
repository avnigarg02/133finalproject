'''squat.py
'''

from std_msgs.msg import Float64

import rclpy
import numpy as np
import tf2_ros

from asyncio            import Future
from rclpy.node         import Node
from geometry_msgs.msg  import TransformStamped
from sensor_msgs.msg    import JointState
from std_msgs.msg       import Header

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


# damped psuedo-inverse to prevent singularities given damping constant gamma
def dinv(J, gamma):
    return J.T @ np.linalg.inv(J @ J.T + gamma**2 * np.eye(len(J)))


class SquatNode(Node):
    # Initialization.
    def __init__(self, name, future):
        # Initialize the node and store the future object (to end).
        super().__init__(name)
        self.future = future

        ##############################################################

        self.move_time = 3.0  # seconds per path segment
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

        # Each waypoint contains the left and right hand's world XYZ positions.
        self.hands0 = np.array([self.T0['larm'][0], self.T0['rarm'][0]])

        # Box bounds in world meters, extending from the starting hands toward the body.
        top_z = self.hands0[:, 2].max()
        box_depth = 0.15
        box_height = 0.50
        self.box_min = np.array([
            self.hands0[:, 0].min() - box_depth, self.hands0[:, 1].min() - 0.10, top_z - box_height,
        ])
        self.box_max = np.array([
            self.hands0[:, 0].max(), self.hands0[:, 1].max() + 0.10, top_z,
        ])

        self.hands_b = self.hands0 + np.array([-box_depth, 0.0, 0.0])
        self.hands_c = self.hands_b + np.array([[0.0, 0.10, 0.0], [0.0, -0.10, 0.0]])
        self.hand_positions_last = self.hands0

        self.hand_front_R = {}
        self.hand_side_R = {}
        for k, sign in (('larm', 1), ('rarm', -1)):
            # The contact normal is local +y on the left and -y on the right.
            front_y = sign * nx()
            front_z = self.T0[k][1][:, 2].copy()
            front_z[0] = 0.0
            front_z /= np.linalg.norm(front_z)
            front_R = np.column_stack((cross(front_y, front_z), front_y, front_z))
            self.hand_front_R[k] = front_R
            self.hand_side_R[k] = Rotz(sign * np.pi / 2) @ front_R

        ##############################################################
        # Setup the logistics of the node:
        # Add publishers to send the joint commands
        # add a TF broadcaster, so the desired pose appears in RVIZ.
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.tfbroad  = tf2_ros.TransformBroadcaster(self)

        # Create the publisher for the condition number.
        self.pubcond = self.create_publisher(Float64, '/condition', 10)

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

    def path(self, t, duration, start, end):
        # Clamp each waypoint to the box before interpolating.
        t = min(max(t, 0.0), duration)
        start = np.clip(start, self.box_min, self.box_max)
        end = np.clip(end, self.box_min, self.box_max)
        return goto(t, duration, start, end)

    def hand_motion(self, k, hand, t):
        # Clamp local time so this hand holds before and after its turn.
        t = min(max(t, 0.0), 2.0 * self.move_time)
        if t < self.move_time:
            start, end = self.hands0[hand], self.hands_b[hand]
            R_start, R_end = self.T0[k][1], self.hand_front_R[k]
        else:
            t -= self.move_time
            start, end = self.hands_b[hand], self.hands_c[hand]
            R_start, R_end = self.hand_front_R[k], self.hand_side_R[k]

        p, v = self.path(t, self.move_time, start, end)
        s, sdot = goto(t, self.move_time, 0.0, 1.0)
        return p, v, Rinter(R_start, R_end, s), winter(R_start, R_end, sdot)

    def task(self, k, q, pd, vd, Rd=None, wd=None):
        (p, R, J) = self.chain(k, q)
        if Rd is None:
            Rd = self.T0[k][1]
            wd = np.zeros(3)
        return (J, np.r_[vd + self.lam * ep(pd, p), wd + self.lam * eR(Rd, R)])

    def update(self):
        # Increment time.  We do so explicitly to avoid system jitter.
        self.t   = self.t   + self.dt
        self.now = self.now + rclpy.time.Duration(seconds=self.dt)
        
        q = self.q

        left_p, left_v, left_R, left_w = self.hand_motion('larm', 0, self.t)
        right_p, right_v, right_R, right_w = self.hand_motion(
            'rarm', 1, self.t - 2.0 * self.move_time)

        # Use current desired velocities and the previous desired positions for feedback.
        left_last, right_last = self.hand_positions_last
        (J1, x1) = self.task('rleg', q, self.T0['rleg'][0], np.zeros(3))
        (Jl, xl) = self.task('larm', q, left_last, left_v, left_R, left_w)
        (Jr, xr) = self.task('rarm', q, right_last, right_v, right_R, right_w)
        (J2, x2) = (np.vstack((Jl, Jr)), np.r_[xl, xr])
        self.hand_positions_last = (left_p, right_p)

        # stack the foot and hand tasks into one 18 x 30 task, solve together
        J = np.vstack((J1, J2))
        x = np.r_[x1, x2]
        qdot = dinv(J, self.gamma) @ x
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
