using System.Diagnostics;
using Microsoft.UI.Xaml;
using SonicStudio.Core.Models;
using SonicStudio.Core.Services;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;

namespace SonicStudio.WinUI;

public partial class App : Application
{
    private readonly Stopwatch _coldStartWatch;
    private MainWindow? _window;
    private StudioController? _controller;

    public App()
    {
        _coldStartWatch = Stopwatch.StartNew();
        InitializeComponent();
    }

    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
        _controller = new StudioController();
        ThemeManager themeManager = new(Resources, _controller.Extensions.ActiveTheme);

        // Parse sonic:// URI activation arguments from command line or LaunchActivatedEventArgs
        SonicUriRoute? uriRoute = SonicUriRouter.TryParse(args.Arguments)
            ?? SonicUriRouter.TryParseCommandLine(Environment.GetCommandLineArgs());

        _window = new MainWindow(_controller, themeManager, uriRoute, _coldStartWatch);
        _window.Closed += (_, _) => _controller.Dispose();
        _window.Activate();
    }
}
