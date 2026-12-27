using System.Xml.Linq;

namespace SonicStudio.Core.Services;

/// <summary>
/// Bilingual localization service (English en-US &amp; Arabic ar-SA) with live RTL FlowDirection support
/// and .resw XML parsing compatibility.
/// </summary>
public sealed class LocalizationService
{
    public const string EnglishCulture = "en-US";
    public const string ArabicCulture = "ar-SA";

    private static readonly Dictionary<string, string> EnStrings = new(StringComparer.OrdinalIgnoreCase)
    {
        ["AppBrand"] = "SONIC",
        ["AppSubtitle"] = "Desktop Harness · WinUI 3",
        ["NavInbox"] = "Inbox",
        ["NavTimeline"] = "Thread Timeline",
        ["NavSwarm"] = "Sub-Agent Swarm",
        ["NavDiagnostics"] = "LSP & Diagnostics",
        ["NavSkills"] = "Skills (skills.sh)",
        ["NavSandbox"] = "Sandbox & MCP",
        ["NavTerminal"] = "Terminal",
        ["NavModels"] = "Model Browser",
        ["NavWorktrees"] = "Worktrees & Diff",
        ["NavContext"] = "Context Manager",
        ["NavMemory"] = "Hermes Memory",
        ["NavAutomations"] = "Automations",
        ["NavTelemetry"] = "Engine Telemetry",
        ["NavBenchmarks"] = "Benchmark Arena",
        ["NavStudio"] = "Malleable Studio",
        ["NavSettings"] = "Settings",
        ["InboxTitle"] = "Inbox",
        ["InboxSubtitle"] = "Flat agent thread inbox · Auto-settle on inactivity or PR merge · Ctrl+K command palette",
        ["InboxActiveSection"] = "ACTIVE THREADS",
        ["InboxSettledSection"] = "SETTLED",
        ["InboxNewThread"] = "+ New Thread",
        ["InboxCommandPalette"] = "Ctrl+K Search",
        ["FilterAll"] = "All",
        ["FilterActive"] = "Active",
        ["FilterNeedsMe"] = "Needs me",
        ["FilterFailed"] = "Failed",
        ["FilterSettled"] = "Settled",
        ["FilterStarred"] = "Starred",
        ["ComposerPlaceholder"] = "Message Sonic Harness · type @ for mentions, / for commands...",
        ["ComposerSend"] = "Send",
        ["ComposerSpeedMode"] = "Sonic Speed Mode",
        ["CapabilitiesPopoverTitle"] = "What can this session do?",
        ["SwarmTitle"] = "Sub-Agent Swarm (15 Roles)",
        ["DiagnosticsTitle"] = "LSP Servers (18) & Unified Diagnostics (30+ Checkers)",
        ["SkillsTitle"] = "Skills Manager & skills.sh Registry",
        ["SandboxTitle"] = "Per-Session Sandbox, CoW Overlay & MCP",
        ["TerminalTitle"] = "Embedded Terminal",
        ["SettingsTitle"] = "Settings Hub",
        ["SettingsLanguage"] = "Language & Text Direction (RTL)",
        ["SettingsTheme"] = "Theme & Accessibility Palette",
        ["SettingsAutoSettle"] = "Inbox Auto-Settle Inactivity (Days)",
        ["SettingsColdStart"] = "Cold-Start Timing",
        ["InspectorToggle"] = "Inspector",
        ["StatusReady"] = "Ready · 120 FPS DirectComposition + Mica"
    };

    private static readonly Dictionary<string, string> ArStrings = new(StringComparer.OrdinalIgnoreCase)
    {
        ["AppBrand"] = "سونيك",
        ["AppSubtitle"] = "منصة سطح المكتب · WinUI 3",
        ["NavInbox"] = "صندوق المحادثات",
        ["NavTimeline"] = "الخط الزمني للجلسة",
        ["NavSwarm"] = "سرب الوكلاء الفرعيين",
        ["NavDiagnostics"] = "خوادم LSP والتشخيصات",
        ["NavSkills"] = "المهارات (skills.sh)",
        ["NavSandbox"] = "الحماية المعزولة و MCP",
        ["NavTerminal"] = "الطرفية المدمجة",
        ["NavModels"] = "متصفح النماذج",
        ["NavWorktrees"] = "فروع العمل والفروقات",
        ["NavContext"] = "إدارة السياق",
        ["NavMemory"] = "ذاكرة هيرميس",
        ["NavAutomations"] = "الأتمتة المجدولة",
        ["NavTelemetry"] = "قياسات المحرك",
        ["NavBenchmarks"] = "ساحة اختبارات الأداء",
        ["NavStudio"] = "الاستوديو المرن",
        ["NavSettings"] = "الإعدادات",
        ["InboxTitle"] = "صندوق المحادثات",
        ["InboxSubtitle"] = "قائمة موحدة لجلسات الوكلاء · تسوية تلقائية عند الخمول أو دمج طلبات الدمج · Ctrl+K",
        ["InboxActiveSection"] = "الجلسات النشطة",
        ["InboxSettledSection"] = "الجلسات المسواة",
        ["InboxNewThread"] = "+ جلسة جديدة",
        ["InboxCommandPalette"] = "بحث Ctrl+K",
        ["FilterAll"] = "الكل",
        ["FilterActive"] = "النشطة",
        ["FilterNeedsMe"] = "تحتاجني",
        ["FilterFailed"] = "فاشلة",
        ["FilterSettled"] = "مسواة",
        ["FilterStarred"] = "مميزة",
        ["ComposerPlaceholder"] = "اكتب رسالة لسونيك · استخدم @ للإشارة أو / للأوامر...",
        ["ComposerSend"] = "إرسال",
        ["ComposerSpeedMode"] = "وضع السرعة الفائقة",
        ["CapabilitiesPopoverTitle"] = "ماذا تستطيع هذه الجلسة فعله؟",
        ["SwarmTitle"] = "سرب الوكلاء الفرعيين (15 دوراً)",
        ["DiagnosticsTitle"] = "خوادم LSP (18) والتشخيصات الموحدة (30+ فاحص)",
        ["SkillsTitle"] = "إدارة المهارات وسجل skills.sh",
        ["SandboxTitle"] = "الحماية المعزولة وطبقة CoW و MCP",
        ["TerminalTitle"] = "الطرفية المدمجة",
        ["SettingsTitle"] = "مركز الإعدادات",
        ["SettingsLanguage"] = "اللغة واتجاه النص (من اليمين لليسار)",
        ["SettingsTheme"] = "المظهر وألوان إمكانية الوصول",
        ["SettingsAutoSettle"] = "أيام الخمول للتسوية التلقائية",
        ["SettingsColdStart"] = "زمن الإقلاع البارد",
        ["InspectorToggle"] = "الفاحص",
        ["StatusReady"] = "جاهز · 120 إطار/ثانية DirectComposition + Mica"
    };

    public string CurrentCulture { get; private set; } = EnglishCulture;

    public bool IsRtl => CurrentCulture.StartsWith("ar", StringComparison.OrdinalIgnoreCase);

    public event Action<string>? CultureChanged;

    public bool SetCulture(string cultureCode)
    {
        if (string.IsNullOrWhiteSpace(cultureCode)) return false;
        string normalized = cultureCode.Trim().StartsWith("ar", StringComparison.OrdinalIgnoreCase)
            ? ArabicCulture
            : EnglishCulture;

        if (CurrentCulture.Equals(normalized, StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        CurrentCulture = normalized;
        CultureChanged?.Invoke(CurrentCulture);
        return true;
    }

    public string Get(string key) => Get(key, CurrentCulture);

    public static string Get(string key, string cultureCode)
    {
        bool isAr = cultureCode.StartsWith("ar", StringComparison.OrdinalIgnoreCase);
        Dictionary<string, string> primary = isAr ? ArStrings : EnStrings;
        if (primary.TryGetValue(key, out string? value))
        {
            return value;
        }
        if (EnStrings.TryGetValue(key, out string? fallback))
        {
            return fallback;
        }
        return key;
    }

    public static IReadOnlyCollection<string> GetAllKeys(string cultureCode)
    {
        bool isAr = cultureCode.StartsWith("ar", StringComparison.OrdinalIgnoreCase);
        return (isAr ? ArStrings : EnStrings).Keys;
    }

    /// <summary>
    /// Parses a standard Windows .resw XML document into a key/value dictionary.
    /// </summary>
    public static Dictionary<string, string> ParseReswXml(string reswXml)
    {
        Dictionary<string, string> result = new(StringComparer.OrdinalIgnoreCase);
        XDocument doc = XDocument.Parse(reswXml);
        if (doc.Root is null) return result;

        foreach (XElement dataEl in doc.Root.Elements("data"))
        {
            string? name = dataEl.Attribute("name")?.Value;
            string? val = dataEl.Element("value")?.Value;
            if (!string.IsNullOrWhiteSpace(name) && val is not null)
            {
                result[name] = val;
            }
        }
        return result;
    }
}
