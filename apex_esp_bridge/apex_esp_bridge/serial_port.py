"""serial_port.py -- the ESP32's USB port: one program, opened without restarting the ESP32. No ROS.

READ ONLY   unless writing is asked for (the bridge's enable_commands), the port is opened with O_RDONLY: whatever bug
            this program has, it CANNOT send anything to the motor controller.
NO RESTART  8 Dec: the ESP32 restarted every time the test program opened the port. The likely reason: the board has a
            circuit for uploading programs that restarts the chip when the control lines DTR and RTS are DIFFERENT.
            Linux switches both on together when a port is opened, which does nothing; pyserial then changes them one
            after the other, so for a moment they differ. Here nobody touches them, and Linux is told not to drop them
            on closing (HUPCL off). TO BE CONFIRMED on the board: the boot number must stay the same when the bridge is
            started again.
ONE READER  two programs reading the same port would each get half of the bytes. flock = the lock pyserial's
            exclusive=True uses too, so the embedded team's tools and this program refuse to run at the same time.
BY NAME     /dev/ttyACM0 depends on the order of plugging in. /dev/serial/by-id names the USB chip: the ESP32's is
            1a86_USB_Single_Serial (CH343), the LiDAR's is a CP2102 and can never be taken by mistake.
"""
import errno
import fcntl
import glob
import os
import select
import termios


class PortError(OSError):
    """The port cannot be opened or has disappeared; the message says what to check."""


def find_esp(dev='/dev'):
    """The ESP32's port, or None if it is not plugged in."""
    fixed = os.path.join(dev, 'apex_esp')
    if os.path.exists(fixed):
        return fixed
    named = sorted(glob.glob(os.path.join(dev, 'serial/by-id/usb-1a86_USB_Single_Serial_*')))
    if named:
        return named[0]
    acm = sorted(glob.glob(os.path.join(dev, 'ttyACM*')))        # a container without /dev/serial; the LiDAR is ttyUSB*
    return acm[0] if len(acm) == 1 else None


class EspPort:

    def __init__(self, path, write=False):
        self.path = path
        try:
            self.fd = os.open(path, (os.O_RDWR if write else os.O_RDONLY) | os.O_NOCTTY | os.O_NONBLOCK)
        except OSError as e:
            hint = {errno.EACCES: 'no permission: user not in the group dialout (container: --group-add dialout)',
                    errno.ENOENT: 'not there: USB cable? (container: is /dev passed in?)'}.get(e.errno, e.strerror)
            raise PortError(e.errno, f'{path}: {hint}') from e
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            a = termios.tcgetattr(self.fd)
            a[0] = a[1] = a[3] = 0                               # raw bytes: no translation, no echo, no lines
            a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL  # 8N1; HUPCL not set, see NO RESTART
            a[4] = a[5] = termios.B921600
            a[6][termios.VMIN], a[6][termios.VTIME] = 0, 0
            termios.tcsetattr(self.fd, termios.TCSANOW, a)
            termios.tcflush(self.fd, termios.TCIFLUSH)           # old bytes from before: their arrival time is wrong
        except (OSError, termios.error) as e:
            os.close(self.fd)
            busy = isinstance(e, BlockingIOError)
            raise PortError(errno.EBUSY if busy else errno.EIO,
                            f'{path}: ' + ('another program is reading it (close it first)' if busy else str(e))) from e

    def read(self, timeout_s):
        """What has arrived (b'' = nothing within timeout_s). PortError when the cable is pulled."""
        try:
            if not select.select([self.fd], [], [], timeout_s)[0]:
                return b''
            b = os.read(self.fd, 4096)
        except BlockingIOError:
            return b''
        except OSError as e:
            raise PortError(e.errno, f'{self.path}: lost ({e.strerror})') from e
        if not b:                                                # "ready" but empty = the device is gone
            raise PortError(errno.EIO, f'{self.path}: lost (the device has disappeared)')
        return b

    def write(self, data):
        """All of it at once, never waiting. PortError if it does not fit: a late command is worse than none."""
        try:
            n = os.write(self.fd, data)
        except (OSError, TypeError) as e:         # TypeError: closed in the meantime
            raise PortError(getattr(e, 'errno', None) or errno.EIO, f'{self.path}: cannot write ({e})') from e
        if n != len(data):
            raise PortError(errno.EIO, f'{self.path}: only {n} of {len(data)} bytes written')

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
