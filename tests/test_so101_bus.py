"""The seed's Feetech protocol self-test (rustypot packet vectors). A debugging tool only."""
from secondlook.arm import so101_bus


def test_packet_vectors():
    so101_bus.selftest()
