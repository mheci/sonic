using Microsoft.UI.Xaml;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;

namespace SonicStudio.WinUI;

public partial class App : Application
{
    private MainWindow? _window;
    private StudioController? _controller;

    public App()
    {
        InitializeComponent();
    }

    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
        _controller = new StudioController();
        ThemeManager themeManager = new(Resources, _controller.Extensions.ActiveTheme);

        _window = new MainWindow(_controller, themeManager);
        _window.Closed += (_, _) => _controller.Dispose();
        _window.Activate();
    }
}
