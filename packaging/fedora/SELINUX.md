# SELinux Guidance for Sonic on Fedora

Fedora ships with SELinux in `Enforcing` mode by default. Sonic is designed to
operate cleanly under Fedora's default targeted policy without disabling
SELinux.

## 1. Default Desktop & User-Session Operation

When installed from the Fedora `.rpm` package, binaries are placed under
`/usr/bin` with standard `bin_t` file contexts and run inside your interactive
user session (`unconfined_t` on Fedora Workstation):

- `sonic` (CLI) and `sonic-desktop` (native Rune GPU shell) require no custom
  SELinux booleans.
- `sonic-agentd` binds exclusively to loopback (`127.0.0.1:11436`) and stores
  SQLite state (`inbox.db`) and audit logs under `$XDG_DATA_HOME/sonic`
  (`~/.local/share/sonic`).
- Per-session Linux sandboxing uses `bubblewrap` (`bwrap`) with unprivileged
  user, mount, PID, and network namespaces plus seccomp-bpf filters. Fedora's
  default kernel and targeted policy permit unprivileged user namespaces for
  desktop sessions.

## 2. Verifying Contexts After Manual or Custom Installs

If you copy or relocate Sonic binaries manually, restore default file labels:

```bash
sudo restorecon -Rv /usr/bin/sonic /usr/bin/sonic-agentd /usr/bin/sonic-desktop
```

Check for any SELinux denials during troubleshooting:

```bash
sudo ausearch -m avc -ts recent | grep -E 'sonic|bwrap'
```

## 3. Running `sonic-agentd` as a User vs. System Service

- **Recommended (User Service)**: Run `sonic-agentd` as a `systemd --user` unit
  so it inherits your session context, Wayland/XDG directories, and user
  keyring access without requiring custom SELinux port labels.
- **System-Wide Service (`init_t` / confined daemon)**: If you run
  `sonic-agentd` under a confined system service, allow loopback binding on
  TCP port `11436` (and `11435` if using local `sonic-server`):

```bash
sudo semanage port -a -t http_port_t -p tcp 11436
```

If an organization uses strict confined user roles (`staff_u` / `user_u`) and
blocks user namespaces globally, verify that `sysctl kernel.unprivileged_userns_clone`
(or Fedora's equivalent `user.max_user_namespaces`) is non-zero before selecting
the `Strict` sandbox profile, or switch to the `Standard` profile in
`.sonic/sandbox.toml`.
