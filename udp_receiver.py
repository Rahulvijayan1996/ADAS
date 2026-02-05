import socket
import struct
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32


class UDPReceiver(Node):
    def __init__(self, host='0.0.0.0', port=5005):
        super().__init__('udp_receiver')

        # Publish VNM control channels
        self.pub_steer = self.create_publisher(Float32, '/vnm/steering_angle', 10)
        self.pub_brake = self.create_publisher(Float32, '/vnm/brake', 10)
        self.pub_throttle = self.create_publisher(Float32, '/vnm/throttle', 10)
        self.pub_clutch = self.create_publisher(Float32, '/vnm/clutch', 10)

        # UDP Socket
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.setblocking(False)

        self.timer = self.create_timer(0.01, self.read_udp)

    def read_udp(self):
        try:
            data, _ = self.sock.recvfrom(4096)
        except BlockingIOError:
            return

        if not data or len(data) < 16:
            return

        try:
            clutch, brake, throttle, steering = struct.unpack('<4f', data[:16])
        except Exception:
            return

        # Publish steering
        msg = Float32()
        msg.data = float(steering)
        self.pub_steer.publish(msg)

        # Publish brake
        msg = Float32()
        msg.data = float(brake)
        self.pub_brake.publish(msg)

        # Publish throttle
        msg = Float32()
        msg.data = float(throttle)
        self.pub_throttle.publish(msg)

        # Publish clutch
        msg = Float32()
        msg.data = float(clutch)
        self.pub_clutch.publish(msg)
        print(f"Received - Clutch: {clutch}, Brake: {brake}, Throttle: {throttle}, Steering: {steering}")

def main():
    rclpy.init()
    node = UDPReceiver()
    try:
        rclpy.spin(node)
        
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
