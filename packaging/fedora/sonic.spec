Name:           sonic
Version:        0.1.0
Release:        1%{?dist}
Summary:        Local-first native desktop agentic coding harness

License:        MIT
URL:            https://github.com/mheci/sonic
Source0:        https://github.com/mheci/sonic/archive/refs/tags/v%{version}.tar.gz

BuildRequires:  cargo
BuildRequires:  rust >= 1.85
BuildRequires:  pkgconfig
BuildRequires:  wayland-devel
BuildRequires:  libxkbcommon-devel
BuildRequires:  libX11-devel
BuildRequires:  libXcursor-devel
BuildRequires:  libXi-devel
BuildRequires:  libXrandr-devel
BuildRequires:  vulkan-loader-devel
BuildRequires:  fontconfig-devel
BuildRequires:  freetype-devel
BuildRequires:  alsa-lib-devel
BuildRequires:  systemd-devel
BuildRequires:  desktop-file-utils

Requires:       ca-certificates
Recommends:     bubblewrap
Recommends:     vulkan-loader
Recommends:     wayland-client
Recommends:     libxkbcommon
Recommends:     libX11
Recommends:     fontconfig

%description
Sonic is a local-first native desktop agentic coding harness combining a Rust
workspace core (sonic CLI, sonic-agentd local daemon, built-in LSP engine,
parallel code checkers, and per-session Linux namespace/seccomp sandbox) with
a native GPU-rendered Rune desktop shell (sonic-desktop).

%prep
%autosetup -n sonic-%{version}

%build
cargo build --release --locked -p sonic-cli -p sonic-agentd -p sonic-desktop

%check
cargo test --locked -p sonic-cli -p sonic-agentd -p sonic-desktop

%install
install -Dm0755 target/release/sonic %{buildroot}%{_bindir}/sonic
install -Dm0755 target/release/sonic-agentd %{buildroot}%{_bindir}/sonic-agentd
install -Dm0755 target/release/sonic-desktop %{buildroot}%{_bindir}/sonic-desktop
install -Dm0644 packaging/fedora/sonic.desktop %{buildroot}%{_datadir}/applications/sonic.desktop
install -Dm0644 packaging/debian/sonic.1 %{buildroot}%{_mandir}/man1/sonic.1
install -Dm0644 assets/logo/sonic-mark.svg %{buildroot}%{_datadir}/icons/hicolor/scalable/apps/sonic.svg
install -Dm0644 assets/logo/sonic-48.png %{buildroot}%{_datadir}/icons/hicolor/48x48/apps/sonic.png
install -Dm0644 assets/logo/sonic-128.png %{buildroot}%{_datadir}/icons/hicolor/128x128/apps/sonic.png
install -Dm0644 assets/logo/sonic-256.png %{buildroot}%{_datadir}/icons/hicolor/256x256/apps/sonic.png
install -Dm0644 assets/logo/sonic-512.png %{buildroot}%{_datadir}/icons/hicolor/512x512/apps/sonic.png
desktop-file-validate %{buildroot}%{_datadir}/applications/sonic.desktop

%files
%license LICENSE
%doc README.md
%doc packaging/fedora/SELINUX.md
%{_bindir}/sonic
%{_bindir}/sonic-agentd
%{_bindir}/sonic-desktop
%{_datadir}/applications/sonic.desktop
%{_mandir}/man1/sonic.1*
%{_datadir}/icons/hicolor/scalable/apps/sonic.svg
%{_datadir}/icons/hicolor/48x48/apps/sonic.png
%{_datadir}/icons/hicolor/128x128/apps/sonic.png
%{_datadir}/icons/hicolor/256x256/apps/sonic.png
%{_datadir}/icons/hicolor/512x512/apps/sonic.png

%changelog
* Sun Dec 27 2026 mheci <274998646+mheci@users.noreply.github.com> - 0.1.0-1
- Initial Fedora Stable release bundling sonic, sonic-agentd, and sonic-desktop.
