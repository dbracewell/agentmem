"""Small network helpers shared by config validation and the LLM client."""

import ipaddress


def is_loopback_host(host: str) -> bool:
    """True if ``host`` is ``localhost`` or a loopback IP (incl. IPv4-mapped IPv6)."""
    name = host.strip().strip("[]").rstrip(".").lower()
    if name == "localhost":
        return True
    try:
        address = ipaddress.ip_address(name.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_loopback
