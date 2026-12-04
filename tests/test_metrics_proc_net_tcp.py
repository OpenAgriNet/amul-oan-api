"""The pool-leak signal: sockets to a self-hosted endpoint by TCP state, read
from /proc/net/tcp{,6} (app/metrics.py)."""

import sys

import pytest

from app import metrics

pytestmark = pytest.mark.skipif(sys.byteorder != "little", reason="fixture is little-endian /proc output")

# Local 10.0.0.9; endpoint 10.0.0.5:8020 (hex 0500000A:1F54) and 10.0.0.6:8878.
TCP = """\
  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 00000000:1F40 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 1 1 0 100 0 0 10 0
   1: 0900000A:A1B2 0500000A:1F54 01 00000000:00000000 00:00000000 00000000     0        0 2 1 0 20 4 30 10 -1
   2: 0900000A:A1B3 0500000A:1F54 08 00000000:00000000 00:00000000 00000000     0        0 3 1 0 20 4 30 10 -1
   3: 0900000A:A1B4 0500000A:1F54 08 00000000:00000000 00:00000000 00000000     0        0 4 1 0 20 4 30 10 -1
   4: 0900000A:A1B5 0600000A:22AE 06 00000000:00000000 00:00000000 00000000     0        0 0 3 0 0 0 0 0 0
   5: garbage
"""
TCP6 = """\
  sl  local_address                         remote_address                        st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 0000000000000000FFFF00000900000A:A1B6 0000000000000000FFFF00000500000A:1F54 08 00000000:00000000 00:00000000 00000000     0        0 5 1 0 20 4 30 10 -1
"""


def test_parse_proc_net_tcp():
    rows = metrics.parse_proc_net_tcp(TCP)
    assert rows[0] == ("0.0.0.0", 0, "LISTEN")
    assert rows[1] == ("10.0.0.5", 8020, "ESTABLISHED")
    assert rows[2] == ("10.0.0.5", 8020, "CLOSE_WAIT")
    assert rows[4] == ("10.0.0.6", 8878, "TIME_WAIT")
    assert len(rows) == 5  # the garbage line is skipped
    assert metrics.parse_proc_net_tcp(TCP6) == [("10.0.0.5", 8020, "CLOSE_WAIT")]


def test_tcp_state_counts_per_endpoint():
    endpoints = {
        "10.0.0.5:8020": frozenset({("10.0.0.5", 8020)}),
        "10.0.0.7:8030": frozenset({("10.0.0.7", 8030)}),
    }
    assert metrics.tcp_state_counts(endpoints, [TCP, TCP6]) == {
        ("10.0.0.5:8020", "ESTABLISHED"): 1,
        ("10.0.0.5:8020", "CLOSE_WAIT"): 3,
        ("10.0.0.7:8030", "ESTABLISHED"): 0,
        ("10.0.0.7:8030", "CLOSE_WAIT"): 0,
    }
