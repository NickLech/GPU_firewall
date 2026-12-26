"""Turn data/mawi.pcap.gz into data/packets.bin and data/rules.bin.

Usage: python3 scripts/prepare_data.py

The first million packets are used to create the rules, the others are saved for
the benchmark. Only IPv4 TCP and UDP packets are kept.
Records have the same layout as Packet and Rule in src/common/classifier.h.
"""
import gzip
import random
import struct

PACKETS_FOR_RULES = 1_000_000
RULES = 8192

PACKET = struct.Struct("<IIHHB3x")
RULE = struct.Struct("<IIIIHHHHB3x")

TCP, UDP = 6, 17
VLAN, IPV4 = 0x8100, 0x0800


def read_pcap(path):
    """Yield the bytes of each packet. The file is cut, so stop at the last complete one."""
    with gzip.open(path) as f:
        f.read(24)  # file header
        try:
            while True:
                header = f.read(16)
                if len(header) < 16:
                    return
                size = struct.unpack("<I", header[8:12])[0]
                data = f.read(size)
                if len(data) < size:
                    return
                yield data
        except EOFError:
            return


def parse(data):
    """Return (src_ip, dst_ip, src_port, dst_port, proto), or None if not usable."""
    ip = 14  # length of the Ethernet header
    while data[ip - 2:ip] == VLAN.to_bytes(2, "big"):
        ip += 4
    if data[ip - 2:ip] != IPV4.to_bytes(2, "big") or len(data) < ip + 20:
        return None
    proto = data[ip + 9]
    fragment = int.from_bytes(data[ip + 6:ip + 8], "big") & 0x1FFF
    ports = ip + (data[ip] & 0x0F) * 4
    if proto not in (TCP, UDP) or fragment or len(data) < ports + 4:
        return None
    return struct.unpack_from("!II", data, ip + 12) + struct.unpack_from("!HH", data, ports) + (proto,)


def make_rule(packet):
    """Generalise a packet: IPs become prefixes, unknown ports become any."""
    src_ip, dst_ip, _, dst_port, proto = packet
    src_mask = 0xFFFFFFFF << (32 - random.choice([8, 16, 24, 32])) & 0xFFFFFFFF
    dst_mask = 0xFFFFFFFF << (32 - random.choice([8, 16, 24, 32])) & 0xFFFFFFFF
    dst_ports = (dst_port, dst_port) if dst_port < 1024 else (0, 65535)
    return (src_ip & src_mask, src_mask, dst_ip & dst_mask, dst_mask, 0, 65535, *dst_ports, proto)


def main():
    random.seed(1)  # same rules at every run
    first = []
    saved = 0
    with open("data/packets.bin", "wb") as out:
        for data in read_pcap("data/mawi.pcap.gz"):
            packet = parse(data)
            if packet is None:
                continue
            if len(first) < PACKETS_FOR_RULES:
                first.append(packet)
            else:
                out.write(PACKET.pack(*packet))
                saved += 1

    rules = {}  # a dict keeps the order and drops duplicates
    while len(rules) < RULES:
        rules[make_rule(random.choice(first))] = None
    with open("data/rules.bin", "wb") as out:
        for rule in rules:
            out.write(RULE.pack(*rule))

    print(f"data/packets.bin: {saved} packets")
    print(f"data/rules.bin: {len(rules)} rules")


if __name__ == "__main__":
    main()
