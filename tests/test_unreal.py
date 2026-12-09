import socket
import subprocess
import sys
import unittest

from pythonosc.osc_message import OscMessage

from speech_demo.unreal import OSC_ADDRESS, OSC_HOST, send_command


class UnrealBridgeTests(unittest.TestCase):
    def test_cli_sends_command_to_local_osc_receiver(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
            receiver.bind((OSC_HOST, 0))
            receiver.settimeout(2)
            port = receiver.getsockname()[1]
            subprocess.run(
                [sys.executable, "-m", "speech_demo.unreal", "--command", "wave", "--port", str(port)],
                check=True,
                capture_output=True,
                timeout=5,
            )
            packet, _ = receiver.recvfrom(1024)

        message = OscMessage(packet)
        self.assertEqual(message.address, OSC_ADDRESS)
        self.assertEqual(message.params, ["wave"])

    def test_unknown_command_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown command"):
            send_command("jump")


if __name__ == "__main__":
    unittest.main()
