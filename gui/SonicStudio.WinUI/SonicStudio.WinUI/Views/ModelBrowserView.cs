using System.Collections.ObjectModel;
using System.Diagnostics;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using SonicStudio.Core.Models;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;
using Windows.ApplicationModel.DataTransfer;

namespace SonicStudio.WinUI.Views;

/// <summary>
/// Flagship 4-Source + Local Disk Model Browser, File/Quant Picker,
/// Resumable Multi-Connection Download Queue, and One-Click Engine Loader.
/// </summary>
public sealed class ModelBrowserView : UserControl
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;
    private readonly ObservableCollection<CatalogModel> _models = [];
    private readonly ListView _modelList;
    private readonly TextBox _searchBox;
    private readonly ComboBox _mirrorBox;
    private readonly StackPanel _sourcePills;
    private readonly StackPanel _formatPills;
    private readonly StackPanel _drawerContent;
    private readonly StackPanel _downloadQueuePanel;
    private readonly TextBlock _statusText;
    private readonly ProgressRing _loadingRing;

    private CatalogSource _activeSource = CatalogSource.LocalDisk;
    private ModelFormatFilter _activeFormat = ModelFormatFilter.All;
    private OpenFaceMirror _activeMirror = OpenFaceMirror.Primary;
    private CatalogModel? _selectedModel;
    private CancellationTokenSource? _searchCts;
    private string _downloadDirectory;

    public ModelBrowserView(StudioController ctrl, ThemeManager theme)
    {
        _ctrl = ctrl;
        _theme = theme;
        _downloadDirectory = Directory.Exists(@"C:\Users\mah\GUFFs")
            ? @"C:\Users\mah\GUFFs"
            : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".sonic", "models");

        Grid root = new() { RowSpacing = 12, Padding = new Thickness(20, 16, 20, 16) };
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Header + Search
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Source + Format pills
        root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) }); // Model list + File drawer
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Download queue

        // Row 0: Header + Search Bar + OpenFace Mirror selector
        Grid topBar = new() { ColumnSpacing = 10 };
        topBar.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        topBar.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        topBar.Children.Add(UiHelpers.MakeHeader(
            _theme,
            "Model Browser & Resumable Downloader",
            "Live catalog across Hugging Face, OpenFace (BEP-19 + BitTorrent v2), PirateFace, HuggingBay (SHA-256 verified), and Local NVMe Disk"));

        StackPanel searchRow = new() { Orientation = Orientation.Horizontal, Spacing = 8, VerticalAlignment = VerticalAlignment.Center };
        _searchBox = new TextBox
        {
            PlaceholderText = "Search models (e.g. gemma-4, qwen, llama, gguf)...",
            Width = 300
        };
        _searchBox.KeyDown += (_, e) =>
        {
            if (e.Key == Windows.System.VirtualKey.Enter)
            {
                _ = RefreshCatalogAsync();
            }
        };

        _mirrorBox = new ComboBox { Width = 148 };
        _mirrorBox.Items.Add("Mirror: openface.co");
        _mirrorBox.Items.Add("Mirror: US");
        _mirrorBox.Items.Add("Mirror: NL");
        _mirrorBox.Items.Add("Mirror: SE");
        _mirrorBox.SelectedIndex = 0;
        _mirrorBox.SelectionChanged += (_, _) =>
        {
            _activeMirror = _mirrorBox.SelectedIndex switch
            {
                1 => OpenFaceMirror.Us,
                2 => OpenFaceMirror.Nl,
                3 => OpenFaceMirror.Se,
                _ => OpenFaceMirror.Primary
            };
            if (_activeSource is CatalogSource.OpenFace or CatalogSource.All)
            {
                _ = RefreshCatalogAsync();
            }
        };

        _loadingRing = new ProgressRing { Width = 20, Height = 20, IsActive = false };
        Button searchBtn = UiHelpers.MakePrimaryButton(_theme, "Search", (_, _) => _ = RefreshCatalogAsync());

        searchRow.Children.Add(_searchBox);
        searchRow.Children.Add(_mirrorBox);
        searchRow.Children.Add(searchBtn);
        searchRow.Children.Add(_loadingRing);
        Grid.SetColumn(searchRow, 1);
        topBar.Children.Add(searchRow);
        root.Children.Add(topBar);

        // Row 1: Source & Format Filter Pills
        StackPanel filterBars = new() { Spacing = 8 };
        _sourcePills = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6 };
        _formatPills = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6 };
        _statusText = new TextBlock
        {
            Text = "Scanning local NVMe models...",
            FontSize = 12,
            Foreground = _theme.Brush("SonicTextMutedBrush")
        };

        RebuildSourcePills();
        RebuildFormatPills();

        filterBars.Children.Add(_sourcePills);
        filterBars.Children.Add(new ScrollViewer
        {
            HorizontalScrollBarVisibility = ScrollBarVisibility.Auto,
            VerticalScrollBarVisibility = ScrollBarVisibility.Disabled,
            Content = _formatPills
        });
        filterBars.Children.Add(_statusText);
        Grid.SetRow(filterBars, 1);
        root.Children.Add(filterBars);

        // Row 2: Virtualized Model List + Right File/Quant Picker Drawer
        Grid split = new() { ColumnSpacing = 14 };
        split.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.4, GridUnitType.Star) });
        split.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.0, GridUnitType.Star) });

        _modelList = new ListView
        {
            SelectionMode = ListViewSelectionMode.Single,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch
        };
        _modelList.SelectionChanged += (_, _) =>
        {
            if (_modelList.SelectedIndex >= 0 && _modelList.SelectedIndex < _models.Count)
            {
                _selectedModel = _models[_modelList.SelectedIndex];
                _ = PopulateFileDrawerAsync(_selectedModel);
            }
        };

        split.Children.Add(UiHelpers.MakeCard(_theme, _modelList, elevated: false, padding: 8));

        _drawerContent = new StackPanel { Spacing = 10 };
        _drawerContent.Children.Add(new TextBlock
        {
            Text = "Select any model to inspect files, quants, SHA-256 hashes, magnet links, and one-click load into Sonic Engine.",
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            TextWrapping = TextWrapping.Wrap
        });

        ScrollViewer drawerScroll = new() { Content = _drawerContent };
        Border drawerCard = UiHelpers.MakeCard(_theme, drawerScroll, elevated: true, padding: 14);
        Grid.SetColumn(drawerCard, 1);
        split.Children.Add(drawerCard);

        Grid.SetRow(split, 2);
        root.Children.Add(split);

        // Row 3: Live Resumable Multi-Connection Download Queue
        _downloadQueuePanel = new StackPanel { Spacing = 6 };
        RefreshDownloadQueueUi();
        Border dlCard = UiHelpers.MakeCard(_theme, _downloadQueuePanel, elevated: false, padding: 10);
        Grid.SetRow(dlCard, 3);
        root.Children.Add(dlCard);

        _ctrl.Downloads.ProgressChanged += snap =>
        {
            DispatcherQueue.TryEnqueue(() => RefreshDownloadQueueUi());
            if (snap.State == DownloadState.Completed)
            {
                DispatcherQueue.TryEnqueue(() =>
                    _ctrl.NotifyStatus($"Download complete: {snap.FileName} (SHA-256 {(snap.Sha256Verified == true ? "verified" : "n/a")})"));
            }
        };

        Content = root;
        Loaded += (_, _) => _ = RefreshCatalogAsync();
    }

    private void RebuildSourcePills()
    {
        _sourcePills.Children.Clear();
        (CatalogSource Source, string Label)[] sources =
        [
            (CatalogSource.All, "All Sources"),
            (CatalogSource.HuggingFace, "Hugging Face"),
            (CatalogSource.OpenFace, "OpenFace"),
            (CatalogSource.PirateFace, "PirateFace"),
            (CatalogSource.HuggingBay, "HuggingBay"),
            (CatalogSource.LocalDisk, "Local Disk")
        ];

        foreach ((CatalogSource src, string label) in sources)
        {
            _sourcePills.Children.Add(UiHelpers.MakePillButton(_theme, label, _activeSource == src, (_, _) =>
            {
                _activeSource = src;
                RebuildSourcePills();
                _ = RefreshCatalogAsync();
            }));
        }
    }

    private void RebuildFormatPills()
    {
        _formatPills.Children.Clear();
        (ModelFormatFilter Filter, string Label)[] filters =
        [
            (ModelFormatFilter.All, "All Formats"),
            (ModelFormatFilter.Gguf, "GGUF"),
            (ModelFormatFilter.Safetensors, "Safetensors"),
            (ModelFormatFilter.Q4K, "Q4_K"),
            (ModelFormatFilter.Q6K, "Q6_K"),
            (ModelFormatFilter.Q80, "Q8_0"),
            (ModelFormatFilter.Bf16, "BF16"),
            (ModelFormatFilter.VisionMmproj, "Vision / mmproj"),
            (ModelFormatFilter.Mtp, "MTP")
        ];

        foreach ((ModelFormatFilter f, string label) in filters)
        {
            _formatPills.Children.Add(UiHelpers.MakePillButton(_theme, label, _activeFormat == f, (_, _) =>
            {
                _activeFormat = f;
                RebuildFormatPills();
                _ = RefreshCatalogAsync();
            }));
        }
    }

    private async Task RefreshCatalogAsync()
    {
        _searchCts?.Cancel();
        _searchCts?.Dispose();
        _searchCts = new CancellationTokenSource();
        CancellationToken ct = _searchCts.Token;

        _loadingRing.IsActive = true;
        _statusText.Text = $"Querying {_activeSource}...";

        try
        {
            (IReadOnlyList<CatalogModel> models, IReadOnlyList<string> warnings) =
                await _ctrl.Catalog.SearchAsync(_activeSource, _searchBox.Text, _activeFormat, _activeMirror, 24, ct);

            if (ct.IsCancellationRequested) return;

            _models.Clear();
            _modelList.Items.Clear();
            foreach (CatalogModel m in models)
            {
                _models.Add(m);
                _modelList.Items.Add(BuildModelRowVisual(m));
            }

            string warnText = warnings.Count > 0 ? $" · Warnings: {string.Join("; ", warnings)}" : string.Empty;
            _statusText.Text = $"{models.Count} model(s) found ({_activeSource}, filter: {_activeFormat}){warnText}";

            if (_models.Count > 0)
            {
                _modelList.SelectedIndex = 0;
            }
        }
        catch (OperationCanceledException)
        {
            // Superseded by newer search
        }
        finally
        {
            _loadingRing.IsActive = false;
        }
    }

    private Border BuildModelRowVisual(CatalogModel m)
    {
        StackPanel sp = new() { Spacing = 5, Padding = new Thickness(6) };

        Grid titleRow = new() { ColumnSpacing = 8 };
        titleRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        titleRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        titleRow.Children.Add(new TextBlock
        {
            Text = m.RepoId,
            FontSize = 14,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush"),
            TextTrimming = TextTrimming.CharacterEllipsis
        });

        StackPanel badges = new() { Orientation = Orientation.Horizontal, Spacing = 5 };
        badges.Children.Add(UiHelpers.MakeBadge(_theme, m.SourceBadge, SourceTone(m.Source)));
        badges.Children.Add(UiHelpers.MakeBadge(_theme, $"RTX 4060: {m.Fit.BadgeText}", FitTone(m.Fit.Tier)));
        if (m.HasMmproj) badges.Children.Add(UiHelpers.MakeBadge(_theme, "Vision+Audio", "accent_secondary"));
        if (m.HasMtp) badges.Children.Add(UiHelpers.MakeBadge(_theme, "MTP", "success"));
        if (!string.IsNullOrWhiteSpace(m.SwarmHealth))
        {
            badges.Children.Add(UiHelpers.MakeBadge(_theme, $"{m.SwarmHealth} ({m.SeederCount ?? 0}s)", SwarmTone(m.SwarmHealth)));
        }
        if (string.Equals(m.VerificationStatus, "byte-verified", StringComparison.OrdinalIgnoreCase))
        {
            badges.Children.Add(UiHelpers.MakeBadge(_theme, "SHA-256 Verified", "success"));
        }

        Grid.SetColumn(badges, 1);
        titleRow.Children.Add(badges);
        sp.Children.Add(titleRow);

        sp.Children.Add(new TextBlock
        {
            Text = m.Summary,
            FontSize = 12,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            TextTrimming = TextTrimming.CharacterEllipsis
        });

        StackPanel meta = new() { Orientation = Orientation.Horizontal, Spacing = 12 };
        meta.Children.Add(new TextBlock { Text = $"Size: {m.SizeDisplay}", FontSize = 11.5, Foreground = _theme.Brush("SonicTextMutedBrush") });
        meta.Children.Add(new TextBlock { Text = $"License: {m.License}", FontSize = 11.5, Foreground = _theme.Brush("SonicTextMutedBrush") });
        if (m.Downloads > 0)
        {
            meta.Children.Add(new TextBlock { Text = $"DL/Seed: {m.Downloads:N0}", FontSize = 11.5, Foreground = _theme.Brush("SonicTextMutedBrush") });
        }
        meta.Children.Add(new TextBlock { Text = m.Fit.DetailText, FontSize = 11.5, Foreground = _theme.ToneBrush(FitTone(m.Fit.Tier)) });
        sp.Children.Add(meta);

        return new Border
        {
            Background = _theme.Brush("SonicSurfaceElevatedBrush"),
            BorderBrush = _theme.Brush("SonicBorderBrush"),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(8),
            Margin = new Thickness(0, 3, 0, 3),
            Child = sp
        };
    }

    private async Task PopulateFileDrawerAsync(CatalogModel model)
    {
        _drawerContent.Children.Clear();
        _drawerContent.Children.Add(new TextBlock
        {
            Text = model.RepoId,
            FontSize = 17,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush"),
            TextWrapping = TextWrapping.Wrap
        });

        StackPanel pillRow = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
        pillRow.Children.Add(UiHelpers.MakeBadge(_theme, model.SourceBadge, SourceTone(model.Source)));
        pillRow.Children.Add(UiHelpers.MakeBadge(_theme, model.Fit.BadgeText, FitTone(model.Fit.Tier)));
        if (model.VerifiedOrg) pillRow.Children.Add(UiHelpers.MakeBadge(_theme, "Verified Org", "success"));
        if (!string.IsNullOrWhiteSpace(model.ScanStatus)) pillRow.Children.Add(UiHelpers.MakeBadge(_theme, $"Scan: {model.ScanStatus}", "accent"));
        _drawerContent.Children.Add(pillRow);

        _drawerContent.Children.Add(new TextBlock
        {
            Text = $"{model.Fit.DetailText}\nDownload Folder: {_downloadDirectory}",
            FontSize = 12,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            TextWrapping = TextWrapping.Wrap
        });

        // Action row: One-click Load (Local Disk) + Copy Magnet (OpenFace/PirateFace) + Launch Magnet
        StackPanel actions = new() { Orientation = Orientation.Horizontal, Spacing = 8 };
        if (model.Source == CatalogSource.LocalDisk && !string.IsNullOrWhiteSpace(model.PrimaryModelFilePath))
        {
            actions.Children.Add(UiHelpers.MakePrimaryButton(_theme, "One-Click Load into Sonic Engine", (_, _) =>
                _ = LoadLocalModelIntoEngineAsync(model)));
        }

        if (!string.IsNullOrWhiteSpace(model.MagnetUri))
        {
            actions.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Copy BitTorrent v2 Magnet", (_, _) =>
            {
                DataPackage pkg = new();
                pkg.SetText(model.MagnetUri);
                Clipboard.SetContent(pkg);
                _ctrl.NotifyStatus($"Copied magnet URI for {model.RepoId}");
            }));
            actions.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Open Magnet", (_, _) =>
            {
                try
                {
                    Process.Start(new ProcessStartInfo(model.MagnetUri) { UseShellExecute = true });
                }
                catch (Exception ex) when (ex is System.ComponentModel.Win32Exception or InvalidOperationException)
                {
                    _ctrl.NotifyStatus($"No magnet handler installed: {ex.Message}");
                }
            }));
        }
        if (actions.Children.Count > 0) _drawerContent.Children.Add(actions);

        TextBlock loadingFiles = new()
        {
            Text = "Fetching file/quant manifest...",
            FontSize = 12,
            Foreground = _theme.Brush("SonicTextMutedBrush")
        };
        _drawerContent.Children.Add(loadingFiles);

        IReadOnlyList<CatalogFile> files;
        try
        {
            files = await _ctrl.Catalog.LoadModelFilesAsync(model, _activeMirror);
        }
        catch (HttpRequestException ex)
        {
            loadingFiles.Text = $"Could not load remote file list: {ex.Message}";
            return;
        }

        _drawerContent.Children.Remove(loadingFiles);
        _drawerContent.Children.Add(new TextBlock
        {
            Text = $"Files & Quantizations ({files.Count})",
            FontSize = 13.5,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush")
        });

        if (files.Count == 0)
        {
            _drawerContent.Children.Add(new TextBlock
            {
                Text = "No GGUF or Safetensors weight files listed in this repo manifest.",
                FontSize = 12,
                Foreground = _theme.Brush("SonicTextMutedBrush")
            });
            return;
        }

        foreach (CatalogFile f in files.Take(32))
        {
            Grid row = new() { ColumnSpacing = 8 };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            StackPanel info = new() { Spacing = 2 };
            info.Children.Add(new TextBlock
            {
                Text = f.FileName,
                FontSize = 12.5,
                FontWeight = FontWeights.SemiBold,
                Foreground = _theme.Brush("SonicTextBrush"),
                TextTrimming = TextTrimming.CharacterEllipsis
            });
            string shaSnippet = !string.IsNullOrWhiteSpace(f.Sha256)
                ? $" · SHA256:{f.Sha256[..Math.Min(10, f.Sha256.Length)]}"
                : string.Empty;
            string role = f.IsMmproj ? " [mmproj]" : (f.IsMtp ? " [MTP]" : string.Empty);
            info.Children.Add(new TextBlock
            {
                Text = $"{f.Format} · {f.Quantization}{role} · {f.SizeDisplay}{shaSnippet}",
                FontSize = 11,
                Foreground = _theme.Brush("SonicTextMutedBrush")
            });
            row.Children.Add(info);

            StackPanel fileBtns = new() { Orientation = Orientation.Horizontal, Spacing = 4, VerticalAlignment = VerticalAlignment.Center };
            if (model.Source == CatalogSource.LocalDisk)
            {
                if (!f.IsMmproj && !f.IsMtp)
                {
                    fileBtns.Children.Add(UiHelpers.MakePrimaryButton(_theme, "Load", (_, _) =>
                        _ = LoadLocalModelIntoEngineAsync(model with { PrimaryModelFilePath = f.Path })));
                }
            }
            else if (!string.IsNullOrWhiteSpace(f.DownloadUrl))
            {
                fileBtns.Children.Add(UiHelpers.MakePrimaryButton(_theme, "Download (4x)", (_, _) =>
                {
                    string targetDir = Path.Combine(_downloadDirectory, SanitizeFolder(model.Name));
                    _ctrl.Downloads.Enqueue(model.RepoId, f.FileName, f.DownloadUrl, targetDir, f.Sha256, f.SizeBytes, connections: 4);
                    RefreshDownloadQueueUi();
                    _ctrl.NotifyStatus($"Queued {f.FileName} (4 parallel Range connections)");
                }));
            }

            if (!string.IsNullOrWhiteSpace(f.MagnetUri))
            {
                fileBtns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Magnet", (_, _) =>
                {
                    DataPackage pkg = new();
                    pkg.SetText(f.MagnetUri);
                    Clipboard.SetContent(pkg);
                    _ctrl.NotifyStatus($"Copied magnet link for {f.FileName}");
                }));
            }

            Grid.SetColumn(fileBtns, 1);
            row.Children.Add(fileBtns);

            _drawerContent.Children.Add(new Border
            {
                Background = _theme.Brush("SonicCodeBgBrush"),
                BorderBrush = _theme.Brush("SonicBorderBrush"),
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(6),
                Padding = new Thickness(8, 6, 8, 6),
                Child = row
            });
        }
    }

    private async Task LoadLocalModelIntoEngineAsync(CatalogModel model)
    {
        if (string.IsNullOrWhiteSpace(model.PrimaryModelFilePath)) return;
        _ctrl.NotifyStatus($"Starting sonic-server & loading {model.Name}...");

        (bool spawnedOk, string spawnMsg) = await _ctrl.Engine.EnsureServerRunningAsync(_ctrl.RepoRoot);
        if (!spawnedOk)
        {
            _ctrl.NotifyStatus(spawnMsg);
        }

        LoadModelRequest req = new(
            ModelPath: model.PrimaryModelFilePath,
            MmprojPath: model.MmprojFilePath,
            MtpPath: model.MtpFilePath,
            MaxContext: 8192,
            TierMode: _ctrl.Telemetry.TierMode,
            KvDType: _ctrl.Telemetry.KvDType);

        (bool ok, string msg) = await _ctrl.Engine.LoadModelAsync(req);
        _ctrl.NotifyStatus(ok ? msg : $"{msg} (Model selected for Studio session)");
    }

    private void RefreshDownloadQueueUi()
    {
        _downloadQueuePanel.Children.Clear();
        IReadOnlyList<DownloadTaskSnapshot> items = _ctrl.Downloads.GetAllSnapshots();

        Grid hdr = new();
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        hdr.Children.Add(new TextBlock
        {
            Text = $"Resumable Multi-Connection Download Queue ({items.Count})",
            FontSize = 13,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush")
        });
        TextBlock dirTxt = new()
        {
            Text = $"Target: {_downloadDirectory}",
            FontSize = 11.5,
            Foreground = _theme.Brush("SonicTextMutedBrush")
        };
        Grid.SetColumn(dirTxt, 1);
        hdr.Children.Add(dirTxt);
        _downloadQueuePanel.Children.Add(hdr);

        if (items.Count == 0)
        {
            _downloadQueuePanel.Children.Add(new TextBlock
            {
                Text = "No active downloads. Pick any file from Hugging Face, OpenFace (BEP-19 WebSeed), PirateFace, or HuggingBay to start a resumable 4-connection transfer with SHA-256 verification.",
                FontSize = 11.5,
                Foreground = _theme.Brush("SonicTextMutedBrush")
            });
            return;
        }

        foreach (DownloadTaskSnapshot dl in items.TakeLast(4))
        {
            Grid row = new() { ColumnSpacing = 10 };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            StackPanel left = new() { Spacing = 4 };
            left.Children.Add(new TextBlock
            {
                Text = $"{dl.FileName} · {dl.State} · {dl.ProgressDisplay} · {dl.SpeedDisplay} · ETA {dl.EtaDisplay}",
                FontSize = 12,
                Foreground = _theme.Brush("SonicTextBrush")
            });
            left.Children.Add(new ProgressBar
            {
                Minimum = 0,
                Maximum = 100,
                Value = dl.ProgressPct,
                Foreground = _theme.ToneBrush(dl.State == DownloadState.Failed ? "danger" : (dl.State == DownloadState.Completed ? "success" : "accent"))
            });
            if (!string.IsNullOrWhiteSpace(dl.ErrorMessage))
            {
                left.Children.Add(new TextBlock { Text = dl.ErrorMessage, FontSize = 11, Foreground = _theme.Brush("SonicDangerBrush") });
            }
            row.Children.Add(left);

            StackPanel btns = new() { Orientation = Orientation.Horizontal, Spacing = 4, VerticalAlignment = VerticalAlignment.Center };
            if (dl.State == DownloadState.Downloading)
            {
                btns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Pause", (_, _) => _ctrl.Downloads.Pause(dl.Id)));
            }
            else if (dl.State is DownloadState.Paused or DownloadState.Failed)
            {
                btns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Resume", (_, _) => _ctrl.Downloads.Resume(dl.Id)));
            }
            if (dl.State is not DownloadState.Completed and not DownloadState.Canceled)
            {
                btns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Cancel", (_, _) => _ctrl.Downloads.Cancel(dl.Id)));
            }
            if (dl.Sha256Verified == true)
            {
                btns.Children.Add(UiHelpers.MakeBadge(_theme, "SHA-256 OK", "success"));
            }
            Grid.SetColumn(btns, 1);
            row.Children.Add(btns);

            _downloadQueuePanel.Children.Add(row);
        }
    }

    private static string SourceTone(CatalogSource s) => s switch
    {
        CatalogSource.LocalDisk => "success",
        CatalogSource.OpenFace => "accent_secondary",
        CatalogSource.PirateFace => "warning",
        CatalogSource.HuggingBay => "accent",
        _ => "default"
    };

    private static string FitTone(VramFitTier t) => t switch
    {
        VramFitTier.GpuOnly => "success",
        VramFitTier.GpuPlusRam => "accent",
        VramFitTier.GpuPlusNvme => "warning",
        _ => "danger"
    };

    private static string SwarmTone(string health) => health.ToLowerInvariant() switch
    {
        "immortal" or "healthy" => "success",
        "vulnerable" => "warning",
        _ => "danger"
    };

    private static string SanitizeFolder(string name)
        => string.Concat(name.Select(c => char.IsLetterOrDigit(c) || c is '-' or '_' or '.' ? c : '_'));
}
