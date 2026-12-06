"""Local classroom behavior analysis and replay."""

import os

# Apply the OpenVINO opt-out before any runtime import, without changing OS-wide settings.
os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"
__version__ = "2.3.1"
