# Sonic on NixOS & Nix Flakes

Sonic provides a first-class, self-contained **Nix flake** (`flake.nix`) plus declarative **NixOS** (`nixosModules.sonic`) and **Home Manager** (`homeManagerModules.sonic`) modules supporting `x86_64-linux` and `aarch64-linux`.

---

## 1. Quick Start (`nix run` & `nix build`)

Ensure flakes are enabled (`experimental-features = nix-command flakes` in `/etc/nix/nix.conf` or `nix.settings.experimental-features`).

```bash
# Build the core CLI + local daemon (sonic, sonic-agentd)
nix build github:mheci/sonic#sonic

# Run the Sonic CLI directly without installing
nix run github:mheci/sonic -- --version
nix run github:mheci/sonic -- doctor --json

# Build the full native Linux GPU desktop shell (anomalyco/rune + Wayland/Vulkan)
nix build github:mheci/sonic#sonic-desktop

# Enter the reproducible contributor devShell (Rust toolchain, clippy, rustfmt, Vulkan/Wayland libs)
nix develop github:mheci/sonic
```

### Flake Outputs Summary

| Output | Description |
|---|---|
| `packages.<system>.sonic` | Core Rust CLI (`sonic`) and background daemon (`sonic-agentd`) |
| `packages.<system>.sonic-desktop` | Full unified native GPU desktop shell (`sonic-desktop`, powered by `anomalyco/rune`) + CLI & daemon |
| `packages.<system>.default` | Alias to `packages.<system>.sonic` |
| `apps.<system>.sonic` | Runnable app entry point for `nix run` |
| `devShells.<system>.default` | Full Rust + Wayland/X11/Vulkan + `bwrap` development environment |
| `nixosModules.sonic` | Declarative `programs.sonic` and `services.sonic` system module |
| `homeManagerModules.sonic` | Declarative per-user Home Manager module (`programs.sonic`) |

---

## 2. NixOS System Configuration (`nixosModules.sonic`)

Add Sonic to your system `flake.nix` inputs and import `sonic.nixosModules.sonic`:

```nix
{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    sonic = {
      url = "github:mheci/sonic";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, sonic, ... }: {
    nixosConfigurations.workstation = nixpkgs.lib.nixosSystem {
      system = "x86_64-linux";
      modules = [
        ./configuration.nix
        sonic.nixosModules.sonic
        ({ pkgs, ... }: {
          # Install Sonic CLI + native Rune desktop shell & desktop entry
          programs.sonic = {
            enable = true;
            package = sonic.packages.${pkgs.system}.sonic-desktop;
          };

          # Run sonic-agentd as a hardened systemd user service on 127.0.0.1:11436
          services.sonic = {
            enable = true;
            port = 11436;
            sandboxBackend = "bwrap"; # enables bubblewrap + user namespaces
          };

          # Required for unprivileged Linux sandbox confinement (ADR-0003)
          security.unprivilegedUsernsClone = true;
          environment.systemPackages = [ pkgs.bubblewrap ];
        })
      ];
    };
  };
}
```

---

## 3. Home Manager Configuration (`homeManagerModules.sonic`)

For user-scoped installation, themes, default sandbox profile, and declarative skills/LSP settings:

```nix
{ pkgs, sonic, ... }:
{
  imports = [ sonic.homeManagerModules.sonic ];

  programs.sonic = {
    enable = true;
    package = sonic.packages.${pkgs.system}.sonic-desktop;
    settings = {
      theme = "dark";
      locale = "en-US"; # or "ar-SA" for Arabic RTL
      inbox = {
        auto_settle_days = 3;
      };
      sandbox = {
        default_profile = "Standard";
      };
      providers = {
        default = "sonic-local";
      };
    };
  };
}
```

---

## 4. GPU, Wayland & CUDA Notes on NixOS

- **Rune GPU Shell (`sonic-desktop`)**: Uses Vulkan over Wayland or X11. Ensure `hardware.graphics.enable = true;` (NixOS 24.11+) is enabled so Mesa / NVIDIA Vulkan ICDs are discovered via `/run/opengl-driver/share/vulkan/icd.d`.
- **Optional Local CUDA Engine (`engine/`)**: Building the CUDA C++20/23 inference backend (`sonic-server`) requires NVIDIA proprietary drivers (`services.xserver.videoDrivers = [ "nvidia" ];`) and `cudaPackages` (`nvcc`, `cublas`). Because CUDA redistributables are unfree, `engine/` is built separately in a CUDA-enabled `devShell` or local `devenv` rather than in the pure open-source `nix flake check` closure.
- **Sandbox Confinement**: `crates/sonic-sandbox` uses `bubblewrap` (`bwrap`), Linux namespaces, cgroups v2, and seccomp-bpf. Ensure `pkgs.bubblewrap` is in `PATH` and unprivileged user namespaces are allowed.

---

## 5. CI Verification & Caching

GitHub Actions (`.github/workflows/ci.yml`, job `package-nix`) validates the flake on every pull request using `DeterminateSystems/nix-installer-action` and `DeterminateSystems/magic-nix-cache-action`:

```bash
nix flake check
nix build .#sonic
./result/bin/sonic --version
```
