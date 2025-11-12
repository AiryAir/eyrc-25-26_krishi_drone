#!/usr/bin/env python3

'''
Time-Based Boost PID Controller with Dual PID Phases for Swift Pico Drone

This controller uses a time-based throttle boost to quickly get close to the setpoint,
then switches through multiple PID phases for optimal control.

Control Strategy:
1. BOOST: Start with high throttle for N seconds to quickly approach setpoint
2. TRANSITION: Switch to intermediate throttle for smooth transition period
3. PID_PRIMARY: Use first set of PID gains for N seconds (initial fine control)
4. PID_SECONDARY: Switch to second set of PID gains for final precision control

The dual PID approach allows for different control strategies - e.g., more aggressive
initial PID for faster convergence, then gentler PID for stable hovering.

Time-based approach provides more predictable behavior than error-based switching.
'''

from swift_msgs.msg import SwiftMsgs
from geometry_msgs.msg import PoseArray
from controller_msg.msg import PIDTune
from error_msg.msg import Error
import rclpy
from rclpy.node import Node
import time


class Swift_Pico_Boost(Node):
    def __init__(self):
        super().__init__('pico_controller_boost')

        # Current position of drone
        self.current_state = [0.0, 0.0, 0.0]

        # Setpoint
        self.desired_state = [-7, 0, 19.6]

        # Command message
        self.cmd = SwiftMsgs()
        self.cmd.rc_roll = 1500
        self.cmd.rc_pitch = 1500
        self.cmd.rc_yaw = 1500
        self.cmd.rc_throttle = 1500

        # PID gains - Primary set (used initially in PID phase)
        self.Kp = [0, 0, 50]
        self.Ki = [0, 0, 0]
        self.Kd = [0, 0, 2500]
        
        # Secondary PID gains (used after primary PID duration)
        self.Kp_secondary = [0, 0, 20]
        self.Ki_secondary = [0, 0, 0]
        self.Kd_secondary = [0, 0, 300]

        # PID variables
        self.error = [0, 0, 0]
        self.prev_error = [0, 0, 0]
        self.differential_error = [0, 0, 0]
        self.sum_error = [0, 0, 0]

        self.min_values = [1000, 1000, 1000]
        self.max_values = [2000, 2000, 2000]

        # Error message
        self.pos_error = Error()

        # BOOST CONTROL PARAMETERS
        self.boost_mode = True
        self.boost_throttle = 1800  # High throttle to approach setpoint quickly
        self.transition_throttle = 1420  # Intermediate throttle before PID
        self.boost_duration = 2.2  # Boost for N seconds (configurable)
        self.transition_duration = 1  # Transition phase duration
        
        # Time tracking for boost phases
        self.boost_start_time = None
        self.transition_start_time = None
        self.pid_start_time = None
        self.boost_phase = "BOOST"  # "BOOST" -> "TRANSITION" -> "PID_PRIMARY" -> "PID_SECONDARY"
        
        # Dual PID phase parameters - EASILY ADJUSTABLE
        self.primary_pid_duration = 1.9  # Use primary PID for 2 seconds (CHANGE THIS VALUE)
        self.using_primary_pid = True  # Track which PID set is active

        self.sample_time = 0.06

        # Publishers
        self.command_pub = self.create_publisher(SwiftMsgs, '/drone_command', 10)
        self.pos_error_pub = self.create_publisher(Error, '/pos_error', 10)
        self.throttle_error_pub = self.create_publisher(Error, '/alt_error', 10)
        self.roll_error_pub = self.create_publisher(Error, '/roll_error', 10)
        self.pitch_error_pub = self.create_publisher(Error, '/pitch_error', 10)
        self.error_max_pub = self.create_publisher(Error, '/error_max', 10)
        self.error_min_pub = self.create_publisher(Error, '/error_min', 10)

        # Subscribers
        self.create_subscription(PoseArray, '/whycon/poses', self.whycon_callback, 1)
        self.create_subscription(PIDTune, "/throttle_pid", self.altitude_set_pid, 1)
        self.create_subscription(PIDTune, '/roll_pid', self.roll_set_pid, 1)
        self.create_subscription(PIDTune, '/pitch_pid', self.pitch_set_pid, 1)

        self.arm()
        self.timer = self.create_timer(self.sample_time, self.pid)

        print("Time-Based Boost Controller with Dual PID Started!")
        print(f"Phase 1: Boost throttle = {self.boost_throttle} for {self.boost_duration} seconds")
        print(f"Phase 2: Transition throttle = {self.transition_throttle} for {self.transition_duration} seconds")
        print(f"Phase 3: Primary PID (Kd=2500) for {self.primary_pid_duration} seconds")
        print(f"Phase 4: Secondary PID (Kd=500) for remaining time")
        print(f"Primary PID gains: Kp={self.Kp[2]}, Ki={self.Ki[2]}, Kd={self.Kd[2]}")
        print(f"Secondary PID gains: Kp={self.Kp_secondary[2]}, Ki={self.Ki_secondary[2]}, Kd={self.Kd_secondary[2]}")

    def disarm(self):
        print("DISARM")
        self.cmd.rc_roll = 1000
        self.cmd.rc_yaw = 1000
        self.cmd.rc_pitch = 1000
        self.cmd.rc_throttle = 1000
        self.cmd.rc_aux4 = 1000
        self.command_pub.publish(self.cmd)

    def arm(self):
        print("ARMING SEQUENCE")
        self.disarm()
        self.cmd.rc_roll = 1500
        self.cmd.rc_yaw = 1500
        self.cmd.rc_pitch = 1500
        self.cmd.rc_throttle = 1500
        self.cmd.rc_aux4 = 2000
        self.command_pub.publish(self.cmd)

    def whycon_callback(self, msg):
        self.current_state[0] = msg.poses[0].position.x 
        self.current_state[1] = msg.poses[0].position.y
        self.current_state[2] = msg.poses[0].position.z

    def altitude_set_pid(self, alt):
        self.Kp[2] = alt.kp * 0.03
        self.Ki[2] = alt.ki * 0.0000001
        self.Kd[2] = alt.kd * 0.6

    def roll_set_pid(self, roll):
        self.Kp[0] = roll.kp * 0.03
        self.Ki[0] = roll.ki * 0.008
        self.Kd[0] = roll.kd * 0.6

    def pitch_set_pid(self, pitch):
        self.Kp[1] = pitch.kp * 0.03
        self.Ki[1] = pitch.ki * 0.008
        self.Kd[1] = pitch.kd * 0.6
    
    def set_boost_duration(self, boost_seconds, transition_seconds=1.0):
        """
        Configure boost timing parameters
        
        Args:
            boost_seconds (float): Duration of boost phase in seconds
            transition_seconds (float): Duration of transition phase in seconds
        """
        self.boost_duration = boost_seconds
        self.transition_duration = transition_seconds
        print(f"Boost duration updated: {boost_seconds}s boost + {transition_seconds}s transition")
    
    def set_dual_pid_config(self, primary_duration, primary_gains=None, secondary_gains=None):
        """
        Configure dual PID parameters
        
        Args:
            primary_duration (float): Duration to use primary PID gains in seconds
            primary_gains (list): [Kp, Ki, Kd] for primary PID (optional)
            secondary_gains (list): [Kp, Ki, Kd] for secondary PID (optional)
        """
        self.primary_pid_duration = primary_duration
        
        if primary_gains:
            self.Kp[2] = primary_gains[0]
            self.Ki[2] = primary_gains[1] 
            self.Kd[2] = primary_gains[2]
            
        if secondary_gains:
            self.Kp_secondary[2] = secondary_gains[0]
            self.Ki_secondary[2] = secondary_gains[1]
            self.Kd_secondary[2] = secondary_gains[2]
            
        print(f"Dual PID config updated:")
        print(f"  Primary PID duration: {primary_duration}s")
        print(f"  Primary gains: Kp={self.Kp[2]}, Ki={self.Ki[2]}, Kd={self.Kd[2]}")
        print(f"  Secondary gains: Kp={self.Kp_secondary[2]}, Ki={self.Ki_secondary[2]}, Kd={self.Kd_secondary[2]}")

    def pid(self):
        # Calculate errors
        self.error[0] = -(self.current_state[0] - self.desired_state[0])
        self.error[1] = (self.current_state[1] - self.desired_state[1])
        self.error[2] = (self.current_state[2] - self.desired_state[2])

        # Calculate differential errors
        self.differential_error[0] = (self.error[0] - self.prev_error[0])
        self.differential_error[1] = (self.error[1] - self.prev_error[1])
        self.differential_error[2] = (self.error[2] - self.prev_error[2])

        # Calculate integral errors
        self.sum_error[0] = (self.sum_error[0] + self.error[0])
        self.sum_error[1] = (self.sum_error[1] + self.error[1])
        self.sum_error[2] = (self.sum_error[2] + self.error[2])

        # BOOST CONTROL LOGIC - TIME BASED
        current_time = time.time()
        throttle_error = abs(self.error[2])
        
        if self.boost_phase == "BOOST":
            # Initialize boost start time on first run
            if self.boost_start_time is None:
                self.boost_start_time = current_time
                print(f"Starting BOOST phase for {self.boost_duration} seconds")
                print(f"Boost throttle: {self.boost_throttle}")
            
            # Phase 1: High throttle boost for specified duration
            self.cmd.rc_throttle = self.boost_throttle
            
            # Check if boost duration has elapsed
            if current_time - self.boost_start_time >= self.boost_duration:
                self.boost_phase = "TRANSITION"
                self.transition_start_time = current_time
                print(f"Boost phase complete after {self.boost_duration}s - Error: {throttle_error:.3f}")
                print(f"Switching to TRANSITION phase for {self.transition_duration}s")
                print(f"Throttle: {self.boost_throttle} -> {self.transition_throttle}")
        
        elif self.boost_phase == "TRANSITION":
            # Phase 2: Intermediate throttle for smooth transition
            self.cmd.rc_throttle = self.transition_throttle
            
            # Check if transition duration has elapsed
            if current_time - self.transition_start_time >= self.transition_duration:
                self.boost_phase = "PID_PRIMARY"
                self.boost_mode = False
                self.pid_start_time = current_time
                self.using_primary_pid = True
                print(f"Transition phase complete after {self.transition_duration}s - Error: {throttle_error:.3f}")
                print(f"Switching to PRIMARY PID control for {self.primary_pid_duration}s")
                print(f"Primary PID gains: Kp={self.Kp[2]}, Ki={self.Ki[2]}, Kd={self.Kd[2]}")
        
        elif self.boost_phase == "PID_PRIMARY":
            # Phase 3: Primary PID control for specified duration
            # Check if we should switch to secondary PID
            if current_time - self.pid_start_time >= self.primary_pid_duration:
                self.boost_phase = "PID_SECONDARY"
                self.using_primary_pid = False
                print(f"Primary PID phase complete after {self.primary_pid_duration}s - Error: {throttle_error:.3f}")
                print("Switching to SECONDARY PID control")
                print(f"Secondary PID gains: Kp={self.Kp_secondary[2]}, Ki={self.Ki_secondary[2]}, Kd={self.Kd_secondary[2]}")
            
            # Use primary PID gains
            throttle_output = (self.error[2] * self.Kp[2] + 
                             self.differential_error[2] * self.Kd[2] + 
                             self.sum_error[2] * self.Ki[2])
            self.cmd.rc_throttle = int(1520 + throttle_output)
            
        else:  # PID_SECONDARY phase
            # Phase 4: Secondary PID control (indefinite)
            throttle_output = (self.error[2] * self.Kp_secondary[2] + 
                             self.differential_error[2] * self.Kd_secondary[2] + 
                             self.sum_error[2] * self.Ki_secondary[2])
            self.cmd.rc_throttle = int(1520 + throttle_output)

        # Roll and Pitch always use PID (they don't need boost)
        roll_output = (self.error[0] * self.Kp[0] + 
                      self.differential_error[0] * self.Kd[0] + 
                      self.sum_error[0] * self.Ki[0])
        
        pitch_output = (self.error[1] * self.Kp[1] + 
                       self.differential_error[1] * self.Kd[1] + 
                       self.sum_error[1] * self.Ki[1])

        self.cmd.rc_roll = int(1500 + roll_output)
        self.cmd.rc_pitch = int(1500 + pitch_output)

        # Limit command values
        if self.cmd.rc_throttle > self.max_values[2]:
            self.cmd.rc_throttle = self.max_values[2]
        if self.cmd.rc_throttle < self.min_values[2]:
            self.cmd.rc_throttle = self.min_values[2]

        if self.cmd.rc_pitch > self.max_values[1]:
            self.cmd.rc_pitch = self.max_values[1]
        if self.cmd.rc_pitch < self.min_values[1]:
            self.cmd.rc_pitch = self.min_values[1]

        if self.cmd.rc_roll > self.max_values[0]:
            self.cmd.rc_roll = self.max_values[0]
        if self.cmd.rc_roll < self.min_values[0]:
            self.cmd.rc_roll = self.min_values[0]

        # Publish command
        self.command_pub.publish(self.cmd)

        # Update previous errors
        self.prev_error[0] = self.error[0]
        self.prev_error[1] = self.error[1]
        self.prev_error[2] = self.error[2]

        # Publish error messages
        self.pos_error.roll_error = self.error[0]
        self.pos_error.pitch_error = self.error[1]
        self.pos_error.throttle_error = self.error[2]
        self.pos_error_pub.publish(self.pos_error)

        # Publish individual error messages
        roll_error_msg = Error()
        roll_error_msg.roll_error = self.error[0]
        self.roll_error_pub.publish(roll_error_msg)

        pitch_error_msg = Error()
        pitch_error_msg.pitch_error = self.error[1]
        self.pitch_error_pub.publish(pitch_error_msg)

        throttle_error_msg = Error()
        throttle_error_msg.throttle_error = self.error[2]
        self.throttle_error_pub.publish(throttle_error_msg)

        # Publish error bounds
        error_max_msg = Error()
        error_max_msg.roll_error = 20.4
        self.error_max_pub.publish(error_max_msg)

        error_min_msg = Error()
        error_min_msg.roll_error = 19.6
        self.error_min_pub.publish(error_min_msg)

        # Debug output (uncomment to see current status)
        # if self.boost_phase == "BOOST" and self.boost_start_time:
        #     elapsed = current_time - self.boost_start_time
        #     print(f"Phase: {self.boost_phase} | Throttle: {self.cmd.rc_throttle} | Time: {elapsed:.1f}/{self.boost_duration}s | Error: {throttle_error:.3f}")
        # elif self.boost_phase == "TRANSITION" and self.transition_start_time:
        #     elapsed = current_time - self.transition_start_time
        #     print(f"Phase: {self.boost_phase} | Throttle: {self.cmd.rc_throttle} | Time: {elapsed:.1f}/{self.transition_duration}s | Error: {throttle_error:.3f}")
        # elif self.boost_phase == "PID_PRIMARY" and self.pid_start_time:
        #     elapsed = current_time - self.pid_start_time
        #     print(f"Phase: {self.boost_phase} | Throttle: {self.cmd.rc_throttle} | Time: {elapsed:.1f}/{self.primary_pid_duration}s | Error: {throttle_error:.3f}")
        # else:
        #     pid_type = "PRIMARY" if self.using_primary_pid else "SECONDARY"
        #     print(f"Phase: {self.boost_phase} ({pid_type}) | Throttle: {self.cmd.rc_throttle} | Error: {throttle_error:.3f}")


def main(args=None):
    rclpy.init(args=args)
    swift_pico_boost = Swift_Pico_Boost()

    try:
        rclpy.spin(swift_pico_boost)
    except KeyboardInterrupt:
        swift_pico_boost.get_logger().info('KeyboardInterrupt, shutting down.\n')
    finally:
        swift_pico_boost.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
