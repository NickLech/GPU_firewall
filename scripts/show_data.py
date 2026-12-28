"""Show what data/packets.bin and data/rules.bin contain.

Usage: python3 scripts/show_data.py [rows]
"""
import struct
import sys
from ipaddress import ip_address

PACKET = struct.Struct("<IIHHB3x")
RULE = struct.Struct("<IIIIHHHHB3x")
PROTOCOL = {6: "TCP", 17: "UDP"}


def read(path, record):
    with open(path, "rb") as f:
        return list(record.iter_unpack(f.read()))


def spread(records, rows):
    """Pick rows at regular distances: neighbouring packets are often identical."""
    return records[::max(1, len(records) // rows)][:rows]


def prefix(ip, mask):
    return f"{ip_address(ip)}/{bin(mask).count('1')}"


def ports(low, high):
    if (low, high) == (0, 65535):
        return "any"
    return str(low) if low == high else f"{low}-{high}"


def print_table(header, table):
    for row in [header] + table:
        print("  {:<20}{:<20}{:<13}{:<13}{}".format(*row))


def main():
    rows = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    header = ("source", "destination", "source port", "dest port", "protocol")

    packets = read("data/packets.bin", PACKET)
    tcp = 100 * sum(p[4] == 6 for p in packets) / len(packets)
    print(f"PACKETS: {len(packets)} ({tcp:.0f}% TCP, {100 - tcp:.0f}% UDP), "
          f"{len(set(packets))} different connections")
    print_table(header, [(str(ip_address(s)), str(ip_address(d)), str(sp), str(dp), PROTOCOL.get(p, p))
                         for s, d, sp, dp, p in spread(packets, rows)])

    rules = read("data/rules.bin", RULE)
    print(f"\nRULES: {len(rules)}")
    print_table(header, [(prefix(s, sm), prefix(d, dm), ports(a, b), ports(lo, hi), PROTOCOL.get(p, p))
                         for s, sm, d, dm, a, b, lo, hi, p in spread(rules, rows)])


if __name__ == "__main__":
    main()