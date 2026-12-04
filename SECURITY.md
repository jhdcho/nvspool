# Security

`nvspool serve` listens on 127.0.0.1 by default. It has no authentication: if you pass `--host` to
listen on a network address, anyone who can reach that address can use the model. Put your own
access control in front of it first.

NVSpool sends no data off your Mac.

To report a security problem, open a private security advisory on this repository
(Security → Report a vulnerability) rather than a public issue.
