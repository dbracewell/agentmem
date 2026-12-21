"""Small network helpers shared by config validation and the LLM client."""

import ipaddress


def is_loopback_host(host: str) -> bool:
    """True if ``host`` is ``localhost`` or a loopback IP (incl. IPv4-mapped IPv6)."""
    name = host.strip()
    bracketed = name.startswith("[") and name.endswith("]")
    if bracketed:  # exactly one pair; "[[::1]]" is left with a bracket and rejected
        name = name[1:-1]
    name = name.rstrip(".").lower()
    if name == "localhost":
        return True
    if "%" in name:
        # A zone id is only valid on an IPv6 literal; anything else is not loopback.
        literal, _, zone = name.partition("%")
        if ":" not in literal or not zone:
            return False
        name = literal
    try:
        address = ipaddress.ip_address(name)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_loopback
