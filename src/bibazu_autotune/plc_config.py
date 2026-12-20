"""Shared PLC connection settings and command-line arguments."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PlcConfig:
    ip: str = "192.168.10.23"
    ams_net_id: str = "10.145.4.14.1.1"
    port: int = 851  # TwinCAT 3 PLC runtime 1 (PORT_TC3PLC1)


def add_plc_arguments(parser):
    defaults = PlcConfig()
    parser.add_argument("--plc-ip", default=defaults.ip)
    parser.add_argument("--ams-net-id", default=defaults.ams_net_id)
    parser.add_argument("--ads-port", type=int, default=defaults.port)
