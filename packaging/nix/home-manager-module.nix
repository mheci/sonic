{ self }:
{
  config,
  lib,
  pkgs,
  ...
}:
let
  cfg = config.programs.sonic;
  tomlFormat = pkgs.formats.toml { };
  defaultPkg = self.packages.${pkgs.stdenv.hostPlatform.system}.sonic;
  defaultDesktopPkg = self.packages.${pkgs.stdenv.hostPlatform.system}.sonic-desktop;
in
{
  options.programs.sonic = {
    enable = lib.mkEnableOption "Sonic desktop agentic coding harness for the current user";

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
        description = "Package providing sonic-desktop.";
      };
    };

    enableDaemon = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Enable systemd user service for sonic-agentd on localhost.";
    };

    daemonPort = lib.mkOption {
      type = lib.types.port;
      default = 11436;
      description = "Loopback TCP port for user-level sonic-agentd.";
    };

    defaultSandboxProfile = lib.mkOption {
      type = lib.types.enum [
        "strict"
        "standard"
        "relaxed"
        "custom"
      ];
      default = "standard";
      description = "Default per-session sandbox profile for Sonic threads.";
    };

    settings = lib.mkOption {
      type = tomlFormat.type;
      default = { };
      description = "Additional configuration written to ~/.config/sonic/config.toml.";
    };
  };

  config = lib.mkIf cfg.enable {
    home.packages =
      [
        cfg.package
        pkgs.bubblewrap
      ]
      ++ lib.optional cfg.desktop.enable cfg.desktop.package;

    home.sessionVariables = {
      SONIC_AGENTD_URL = "http://127.0.0.1:${toString cfg.daemonPort}";
      SONIC_SANDBOX_PROFILE = cfg.defaultSandboxProfile;
    };

    xdg.configFile."sonic/config.toml" = {
      source = tomlFormat.generate "sonic-config.toml" (
        lib.recursiveUpdate
          {
            daemon = {
              host = "127.0.0.1";
              port = cfg.daemonPort;
            };
            sandbox = {
              default_profile = cfg.defaultSandboxProfile;
            };
          }
          cfg.settings
      );
    };

    systemd.user.services.sonic-agentd = lib.mkIf cfg.enableDaemon {
      Unit = {
        Description = "Sonic Local Agent Daemon (User)";
        After = [ "graphical-session.target" ];
      };
      Service = {
        ExecStart = "${cfg.package}/bin/sonic-agentd";
        Restart = "on-failure";
        RestartSec = 3;
        Environment = [
          "SONIC_HOST=127.0.0.1"
          "SONIC_PORT=${toString cfg.daemonPort}"
          "SONIC_SANDBOX_PROFILE=${cfg.defaultSandboxProfile}"
        ];
      };
      Install = {
        WantedBy = [ "default.target" ];
      };
    };
  };
}
