{
  description = "Sonic — local-first native desktop agentic coding harness";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
      pkgsFor = system: import nixpkgs { inherit system; };
      version = "0.1.0";
    in
    {
      packages = forAllSystems (
        system:
        let
          pkgs = pkgsFor system;
          lib = pkgs.lib;

          desktopRuntimeLibs = [
            pkgs.zstd
            pkgs.sqlite
            pkgs.wayland
            pkgs.libxkbcommon
            pkgs.vulkan-loader
            pkgs.xorg.libX11
            pkgs.xorg.libXcursor
            pkgs.xorg.libXi
            pkgs.xorg.libXrandr
            pkgs.fontconfig
            pkgs.freetype
            pkgs.alsa-lib
            pkgs.udev
          ];

          sonic = pkgs.rustPlatform.buildRustPackage {
            pname = "sonic";
            inherit version;
            src = ./.;

            cargoLock = {
              lockFile = ./Cargo.lock;
              allowBuiltinFetchGit = true;
            };

            nativeBuildInputs = [
              pkgs.pkg-config
            ];

            nativeCheckInputs = [
              pkgs.git
            ];

            buildInputs = [
              pkgs.zstd
              pkgs.sqlite
            ];

            env.ZSTD_SYS_USE_PKG_CONFIG = true;

            cargoBuildFlags = [
              "-p"
              "sonic-cli"
              "-p"
              "sonic-agentd"
            ];

            cargoTestFlags = [
              "-p"
              "sonic-cli"
              "-p"
              "sonic-agentd"
            ];

            postInstall = ''
              if [ -f packaging/debian/sonic.1 ]; then
                install -Dm644 packaging/debian/sonic.1 "$out/share/man/man1/sonic.1"
              fi
            '';

            meta = with lib; {
              description = "Local-first native desktop agentic coding harness CLI and local daemon";
              homepage = "https://github.com/mheci/sonic";
              license = licenses.mit;
              platforms = platforms.linux;
              mainProgram = "sonic";
            };
          };

          sonic-desktop = pkgs.rustPlatform.buildRustPackage {
            pname = "sonic-desktop";
            inherit version;
            src = ./.;

            cargoLock = {
              lockFile = ./Cargo.lock;
              allowBuiltinFetchGit = true;
            };

            nativeBuildInputs = [
              pkgs.pkg-config
              pkgs.makeWrapper
            ];

            nativeCheckInputs = [
              pkgs.git
            ];

            buildInputs = desktopRuntimeLibs;

            env.ZSTD_SYS_USE_PKG_CONFIG = true;

            cargoBuildFlags = [
              "-p"
              "sonic-desktop"
            ];

            cargoTestFlags = [
              "-p"
              "sonic-desktop"
            ];

            postInstall = ''
              wrapProgram "$out/bin/sonic-desktop" \
                --prefix LD_LIBRARY_PATH : "${lib.makeLibraryPath desktopRuntimeLibs}"

              if [ -f packaging/debian/sonic.desktop ]; then
                install -Dm644 packaging/debian/sonic.desktop "$out/share/applications/sonic.desktop"
                substituteInPlace "$out/share/applications/sonic.desktop" \
                  --replace-quiet "/usr/bin/sonic-desktop" "$out/bin/sonic-desktop" \
                  --replace-quiet "/usr/bin/sonic" "${sonic}/bin/sonic"
              fi

              if [ -f assets/logo/sonic-mark.svg ]; then
                install -Dm644 assets/logo/sonic-mark.svg "$out/share/icons/hicolor/scalable/apps/sonic.svg"
              fi
              for size in 48 128 256 512; do
                if [ -f "assets/logo/sonic-''${size}.png" ]; then
                  install -Dm644 "assets/logo/sonic-''${size}.png" \
                    "$out/share/icons/hicolor/''${size}x''${size}/apps/sonic.png"
                fi
              done
            '';

            meta = with lib; {
              description = "Sonic unified native Rune GPU desktop app";
              homepage = "https://github.com/mheci/sonic";
              license = licenses.mit;
              platforms = platforms.linux;
              mainProgram = "sonic-desktop";
            };
          };
        in
        {
          inherit sonic sonic-desktop;
          default = sonic;
        }
      );

      apps = forAllSystems (system: {
        sonic = {
          type = "app";
          program = "${self.packages.${system}.sonic}/bin/sonic";
        };
        sonic-agentd = {
          type = "app";
          program = "${self.packages.${system}.sonic}/bin/sonic-agentd";
        };
        sonic-desktop = {
          type = "app";
          program = "${self.packages.${system}.sonic-desktop}/bin/sonic-desktop";
        };
        default = self.apps.${system}.sonic;
      });

      checks = forAllSystems (system: {
        sonic = self.packages.${system}.sonic;
      });

      devShells = forAllSystems (
        system:
        let
          pkgs = pkgsFor system;
          lib = pkgs.lib;
          gpuLibs = [
            pkgs.wayland
            pkgs.libxkbcommon
            pkgs.vulkan-loader
            pkgs.xorg.libX11
            pkgs.xorg.libXcursor
            pkgs.xorg.libXi
            pkgs.xorg.libXrandr
            pkgs.fontconfig
            pkgs.freetype
            pkgs.alsa-lib
            pkgs.udev
          ];
        in
        {
          default = pkgs.mkShell {
            packages = [
              pkgs.rustc
              pkgs.cargo
              pkgs.rustfmt
              pkgs.clippy
              pkgs.rust-analyzer
              pkgs.pkg-config
              pkgs.zstd
              pkgs.sqlite
              pkgs.bubblewrap
            ] ++ gpuLibs;

            LD_LIBRARY_PATH = lib.makeLibraryPath gpuLibs;
          };
        }
      );

      nixosModules = {
        sonic = import ./packaging/nix/nixos-module.nix { inherit self; };
        default = self.nixosModules.sonic;
      };

      homeManagerModules = {
        sonic = import ./packaging/nix/home-manager-module.nix { inherit self; };
        default = self.homeManagerModules.sonic;
      };
    };
}
