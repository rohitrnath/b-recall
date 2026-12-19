"""Restrict Python socket connections to local inference."""


def block_network_except_loopback():
    """Allow only loopback (127.0.0.0/8, ::1, AF_UNIX) connections; everything else raises."""
    import ipaddress
    import socket

    if getattr(socket.socket.connect, "_b_recall_guard", False):
        return
    orig_connect = socket.socket.connect
    orig_create = socket.create_connection

    def _ok(addr) -> bool:
        if isinstance(addr, (str, bytes)):          # AF_UNIX path
            return True
        host = addr[0]
        if host in ("localhost",):
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False                             # hostnames other than localhost: no DNS, no egress

    def connect(self, addr):
        if not _ok(addr):
            raise OSError(f"network disabled by --offline (loopback only): {addr!r}")
        return orig_connect(self, addr)

    def create_connection(addr, *a, **kw):
        if not _ok(addr):
            raise OSError(f"network disabled by --offline (loopback only): {addr!r}")
        return orig_create(addr, *a, **kw)

    connect._b_recall_guard = True
    socket.socket.connect = connect                  # type: ignore[assignment]
    socket.create_connection = create_connection     # type: ignore[assignment]
