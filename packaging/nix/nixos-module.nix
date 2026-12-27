{ self }:
{
  config,
  lib,
  pkgs,
  ...
}:
let
  cfgProgram = config.programs.sonic;
  cfgService = config.services.sonic;
  defaultPkg = self.packages.${pkgs.stdenv.hostPlatform.system}.sonic;
  defaultDesktopPkg = self.packages.${pkgs.stdenv.hostPlatform.system}.sonic-desktop;
in
{
  options = {
    programs.sonic = {
      enable = lib.mkEnableOption "Sonic desktop agentic coding harness CLI and daemon";

      package = lib.mkOption {
        type = lib.types.package;
        default = defaultPkg;
        description = "Package providing sonic and sonic-agentd binaries.";
      };

      desktop = {
        enable = lib.mkEnableOption "Sonic unified native Rune GPU desktop app (sonic-desktop)";

        package = lib.mkOption {
          type = lib.types.package;
          default = defaultDesktopPkg;
          description = "Package providing the sonic-desktop binary.";
        };
      };

      enableBubblewrap = lib.mkOption {
        type = lib.types.bool;
        default = true;
        description = "Install bubblewrap (bwrap) alongside Sonic for per-session Linux sandboxing.";
      };

      defaultSandboxProfile = lib.mkOption {
        type = lib.types.enum [
          "strict"
          "standard"
          "relaxed"
          "custom"
        ];
        default = "standard";
        description = "Default per-session sandbox profile exported via SONIC_SANDBOX_PROFILE.";
      };
    };

    services.sonic = {
      enable = lib.mkEnableOption "Sonic local background agent daemon (sonic-agentd)";

      package = lib.mkOption {
        type = lib.types.package;
        default = defaultPkg;
        description = "Package providing the sonic-agentd binary.";
      };

      host = lib.mkOption {
        type = lib.types.str;
        default = "127.0.0.1";
        description = "Listen address for sonic-agentd.";
      };

      port = lib.mkOption {
        type = lib.types.port;
        default = 11436;
        description = "TCP port for sonic-agentd HTTP/SSE API.";
      };

      dataDir = lib.mkOption {
        type = lib.types.str;
        default = "/var/lib/sonic";
        description = "State directory for sonic-agentd SQLite store and hash-chained audit logs.";
      };

      openFirewall = lib.mkOption {
        type = lib.types.bool;
        default = false;
        description = "Whether to open the sonic-agentd port in the NixOS firewall (leave false for local-only loopback).";
      };

      extraArgs = lib.mkOption {
        type = lib.types.listOf lib.types.str;
        default = [ ];
        description = "Additional CLI arguments passed to sonic-agentd.";
      };
    };
  };

  config = lib.mkMerge [
    (lib.mkIf cfgProgram.enable {
      environment.systemPackages =
        [ cfgProgram.package ]
        ++ lib.optional cfgProgram.desktop.enable cfgProgram.desktop.package
        ++ lib.optional cfgProgram.enableBubblewrap pkgs.bubblewrap;

      environment.variables = {
        SONIC_SANDBOX_PROFILE = cfgProgram.defaultSandboxProfile;
      };
    })

    (lib.mkIf cfgService.enable {
      systemd.services.sonic-agentd = {
        description = "Sonic Local Agent Daemon";
        wantedBy = [ "multi-user.target" ];
        after = [ "network-online.target" ];
        wants = [ "network-online.target" ];

        environment = {
          SONIC_HOST = cfgService.host;
          SONIC_PORT = toString cfgService.port;
          SONIC_DATA_DIR = cfgService.dataDir;
        };

        serviceConfig = {
          ExecStart = "${cfgService.package}/bin/sonic-agentd ${lib.escapeShellArgs cfgService.extraArgs}";
          Restart = "on-failure";
          RestartSec = "3s";
          DynamicUser = true;
          StateDirectory = "sonic";
          NoNewPrivileges = true;
          PrivateTmp = true;
          ProtectSystem = "strict";
          ProtectHome = "read-only";
          ProtectKernelTunables = true;
          ProtectKernelModules = true;
          ProtectControlGroups = true;
          RestrictAddressFamilies = [
            "AF_INET"
            "AF_INET6"
            "AF_UNIX"
          ];
          LockPersonality = true;
        };
      };

      networking.firewall.allowedTCPPorts = lib.mkIf cfgService.openFirewall [ cfgService.port ];
    })
  ];
}
