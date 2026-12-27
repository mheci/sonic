//! Lightweight fallback symbol/outline parser covering 55+ file extensions when no LSP binary is installed.

use crate::protocol::{DocumentSymbol, Location, Position, Range, SymbolInformation, SymbolKind};
use regex::Regex;
use std::path::Path;
use std::sync::LazyLock;

/// All file extensions supported by the lightweight fallback outline parser (55+ extensions).
pub const FALLBACK_SUPPORTED_EXTENSIONS: &[&str] = &[
    // Systems & C-family
    "rs",
    "c",
    "h",
    "cc",
    "cpp",
    "cxx",
    "hh",
    "hpp",
    "hxx",
    "cu",
    "cuh",
    "m",
    "mm",
    "zig",
    // Go, JVM, .NET
    "go",
    "java",
    "kt",
    "kts",
    "scala",
    "cs",
    "csx",
    "fs",
    "swift",
    // Web & Scripting
    "ts",
    "tsx",
    "mts",
    "cts",
    "js",
    "jsx",
    "mjs",
    "cjs",
    "svelte",
    "astro",
    "vue",
    "py",
    "pyi",
    "rb",
    "php",
    "lua",
    "pl",
    "pm",
    "dart",
    "r",
    "jl",
    // Functional & BEAM
    "ex",
    "exs",
    "erl",
    "hs",
    "ml",
    "mli",
    // Shell & Ops
    "sh",
    "bash",
    "zsh",
    "fish",
    "ps1",
    "psm1",
    "dockerfile",
    "tf",
    "tfvars",
    "hcl",
    "nix",
    // Data, Markup, Docs & Build
    "json",
    "jsonc",
    "yaml",
    "yml",
    "toml",
    "html",
    "htm",
    "css",
    "scss",
    "less",
    "tex",
    "bib",
    "md",
    "markdown",
    "sql",
    "proto",
    "graphql",
    "gql",
    "cmake",
    "mk",
];

/// Exact basenames supported by the fallback outline parser (without an extension).
pub const FALLBACK_SUPPORTED_FILENAMES: &[&str] = &[
    "Dockerfile",
    "Containerfile",
    "Makefile",
    "GNUmakefile",
    "CMakeLists.txt",
];

/// Extracted lightweight outline symbol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutlineSymbol {
    /// Identifier name.
    pub name: String,
    /// LSP symbol kind.
    pub kind: SymbolKind,
    /// Zero-based line number.
    pub line: u32,
    /// Zero-based starting column.
    pub col: u32,
    /// Optional detail snippet (signature or declaration header).
    pub detail: Option<String>,
}

impl OutlineSymbol {
    /// Converts this outline symbol into a standard LSP `DocumentSymbol`.
    #[must_use]
    pub fn to_document_symbol(&self) -> DocumentSymbol {
        let start = Position {
            line: self.line,
            character: self.col,
        };
        let end = Position {
            line: self.line,
            character: self.col + u32::try_from(self.name.len()).unwrap_or(0),
        };
        let range = Range { start, end };
        DocumentSymbol {
            name: self.name.clone(),
            detail: self.detail.clone(),
            kind: self.kind as u32,
            range,
            selection_range: range,
            children: Vec::new(),
        }
    }

    /// Converts this outline symbol into an LSP `SymbolInformation` bound to `uri`.
    #[must_use]
    pub fn to_symbol_information(&self, uri: &str) -> SymbolInformation {
        let start = Position {
            line: self.line,
            character: self.col,
        };
        let end = Position {
            line: self.line,
            character: self.col + u32::try_from(self.name.len()).unwrap_or(0),
        };
        SymbolInformation {
            name: self.name.clone(),
            kind: self.kind as u32,
            location: Location {
                uri: uri.to_owned(),
                range: Range { start, end },
            },
            container_name: None,
        }
    }
}

/// Returns whether the fallback parser recognizes the extension or filename of `path`.
#[must_use]
pub fn supports_path(path: &Path) -> bool {
    if let Some(name) = path.file_name().and_then(|n| n.to_str())
        && FALLBACK_SUPPORTED_FILENAMES
            .iter()
            .any(|candidate| name == *candidate || name.starts_with(&format!("{candidate}.")))
    {
        return true;
    }
    path.extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .is_some_and(|ext| FALLBACK_SUPPORTED_EXTENSIONS.contains(&ext.as_str()))
}

#[derive(Debug, Clone, Copy)]
enum LanguageFamily {
    Rust,
    CFamily,
    Go,
    Python,
    JsTs,
    CSharpJavaKotlin,
    RubyElixir,
    Php,
    Lua,
    Shell,
    Zig,
    Swift,
    Nix,
    Terraform,
    Dockerfile,
    YamlToml,
    Json,
    Css,
    Html,
    Markdown,
    Latex,
    Sql,
    ProtoGraphql,
    MakeCmake,
    Functional,
    Generic,
}

#[must_use]
fn classify_path(path: &Path) -> LanguageFamily {
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        if name.starts_with("Dockerfile") || name.starts_with("Containerfile") {
            return LanguageFamily::Dockerfile;
        }
        if name == "Makefile" || name == "GNUmakefile" || name == "CMakeLists.txt" {
            return LanguageFamily::MakeCmake;
        }
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("rs") => LanguageFamily::Rust,
        Some(
            "c" | "h" | "cc" | "cpp" | "cxx" | "hh" | "hpp" | "hxx" | "cu" | "cuh" | "m" | "mm",
        ) => LanguageFamily::CFamily,
        Some("go") => LanguageFamily::Go,
        Some("py" | "pyi") => LanguageFamily::Python,
        Some(
            "ts" | "tsx" | "mts" | "cts" | "js" | "jsx" | "mjs" | "cjs" | "svelte" | "astro"
            | "vue",
        ) => LanguageFamily::JsTs,
        Some("cs" | "csx" | "java" | "kt" | "kts" | "scala" | "dart") => {
            LanguageFamily::CSharpJavaKotlin
        }
        Some("rb" | "ex" | "exs" | "jl") => LanguageFamily::RubyElixir,
        Some("php") => LanguageFamily::Php,
        Some("lua") => LanguageFamily::Lua,
        Some("sh" | "bash" | "zsh" | "fish" | "ps1" | "psm1" | "pl" | "pm") => {
            LanguageFamily::Shell
        }
        Some("zig") => LanguageFamily::Zig,
        Some("swift") => LanguageFamily::Swift,
        Some("nix") => LanguageFamily::Nix,
        Some("tf" | "tfvars" | "hcl") => LanguageFamily::Terraform,
        Some("dockerfile") => LanguageFamily::Dockerfile,
        Some("yaml" | "yml" | "toml") => LanguageFamily::YamlToml,
        Some("json" | "jsonc") => LanguageFamily::Json,
        Some("css" | "scss" | "less") => LanguageFamily::Css,
        Some("html" | "htm") => LanguageFamily::Html,
        Some("md" | "markdown") => LanguageFamily::Markdown,
        Some("tex" | "bib") => LanguageFamily::Latex,
        Some("sql") => LanguageFamily::Sql,
        Some("proto" | "graphql" | "gql") => LanguageFamily::ProtoGraphql,
        Some("cmake" | "mk") => LanguageFamily::MakeCmake,
        Some("hs" | "ml" | "mli" | "fs" | "erl" | "r") => LanguageFamily::Functional,
        _ => LanguageFamily::Generic,
    }
}

struct PatternRule {
    regex: Regex,
    kind: SymbolKind,
}

impl PatternRule {
    fn new(pattern: &str, kind: SymbolKind) -> Self {
        Self {
            regex: Regex::new(pattern).expect("builtin fallback symbol regex must compile"),
            kind,
        }
    }
}

static RUST_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(
            r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Function,
        ),
        PatternRule::new(
            r"^\s*(?:pub(?:\([^)]*\))?\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Struct,
        ),
        PatternRule::new(
            r"^\s*(?:pub(?:\([^)]*\))?\s+)?enum\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Enum,
        ),
        PatternRule::new(
            r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?trait\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Interface,
        ),
        PatternRule::new(
            r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Module,
        ),
        PatternRule::new(
            r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const|static)\s+([A-Z_][A-Z0-9_]*)",
            SymbolKind::Constant,
        ),
    ]
});

static C_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(
            r"^\s*(?:template\s*<[^>]*>\s*)?(?:class|struct)\s+(?:[A-Z0-9_]+\s+)?([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Struct,
        ),
        PatternRule::new(
            r"^\s*enum(?:\s+class)?\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Enum,
        ),
        PatternRule::new(
            r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_:]*)",
            SymbolKind::Namespace,
        ),
        PatternRule::new(
            r"^\s*#define\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Constant,
        ),
        PatternRule::new(
            r"^\s*(?:__global__|__device__|__host__|static|inline|virtual|extern|constexpr|\w[\w:<>\*&]*)\s+(?:[\w:<>\*&]+\s+)*([A-Za-z_][A-Za-z0-9_:~]*)\s*\([^;]*$",
            SymbolKind::Function,
        ),
    ]
});

static GO_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(
            r"^\s*func\s+(?:\([^)]+\)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\(",
            SymbolKind::Function,
        ),
        PatternRule::new(
            r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+struct\b",
            SymbolKind::Struct,
        ),
        PatternRule::new(
            r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+interface\b",
            SymbolKind::Interface,
        ),
        PatternRule::new(
            r"^\s*package\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Package,
        ),
    ]
});

static PYTHON_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(
            r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
            SymbolKind::Function,
        ),
        PatternRule::new(
            r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)\s*[\(:]",
            SymbolKind::Class,
        ),
        PatternRule::new(r"^([A-Z][A-Z0-9_]{2,})\s*=", SymbolKind::Constant),
    ]
});

static JSTS_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(
            r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\*?\s+([A-Za-z_$][A-Za-z0-9_$]*)",
            SymbolKind::Function,
        ),
        PatternRule::new(
            r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)",
            SymbolKind::Class,
        ),
        PatternRule::new(
            r"^\s*(?:export\s+)?interface\s+([A-Za-z_$][A-Za-z0-9_$]*)",
            SymbolKind::Interface,
        ),
        PatternRule::new(
            r"^\s*(?:export\s+)?enum\s+([A-Za-z_$][A-Za-z0-9_$]*)",
            SymbolKind::Enum,
        ),
        PatternRule::new(
            r"^\s*(?:export\s+)?type\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=",
            SymbolKind::Struct,
        ),
        PatternRule::new(
            r"^\s*(?:export\s+)?const\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>",
            SymbolKind::Function,
        ),
    ]
});

static JVM_NET_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(
            r"^\s*(?:public|private|protected|internal|open|sealed|abstract|final|static|partial|data|\s)*(?:class|record|object)\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Class,
        ),
        PatternRule::new(
            r"^\s*(?:public|private|protected|internal|sealed|\s)*interface\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Interface,
        ),
        PatternRule::new(
            r"^\s*(?:public|private|protected|internal|\s)*struct\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Struct,
        ),
        PatternRule::new(
            r"^\s*(?:public|private|protected|internal|\s)*enum\s+(?:class\s+)?([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Enum,
        ),
        PatternRule::new(
            r"^\s*(?:public|private|protected|internal|override|suspend|inline|static|async|virtual|\s)*(?:fun|def)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
            SymbolKind::Method,
        ),
        PatternRule::new(
            r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_.]*)",
            SymbolKind::Namespace,
        ),
    ]
});

static RUBY_ELIXIR_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(
            r"^\s*(?:defmodule|module)\s+([A-Za-z_][A-Za-z0-9_.:]*)",
            SymbolKind::Module,
        ),
        PatternRule::new(
            r"^\s*(?:class|struct)\s+([A-Za-z_][A-Za-z0-9_:]*)",
            SymbolKind::Class,
        ),
        PatternRule::new(
            r"^\s*(?:defp?|function)\s+([A-Za-z_][A-Za-z0-9_?!.]*)",
            SymbolKind::Function,
        ),
    ]
});

static PHP_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(
            r"^\s*(?:abstract\s+|final\s+)?class\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Class,
        ),
        PatternRule::new(
            r"^\s*(?:interface|trait)\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Interface,
        ),
        PatternRule::new(
            r"^\s*(?:public|private|protected|static|\s)*function\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Function,
        ),
    ]
});

static LUA_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![PatternRule::new(
        r"^\s*(?:local\s+)?function\s+([A-Za-z_][A-Za-z0-9_.:]*)\s*\(",
        SymbolKind::Function,
    )]
});

static SHELL_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(
            r"^\s*(?:function|sub)\s+([A-Za-z_][A-Za-z0-9_-]*)",
            SymbolKind::Function,
        ),
        PatternRule::new(
            r"^\s*([A-Za-z_][A-Za-z0-9_-]*)\s*\(\)\s*\{?",
            SymbolKind::Function,
        ),
    ]
});

static ZIG_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(
            r"^\s*(?:pub\s+)?(?:export\s+)?(?:inline\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Function,
        ),
        PatternRule::new(
            r"^\s*(?:pub\s+)?const\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:packed\s+|extern\s+)?struct\b",
            SymbolKind::Struct,
        ),
        PatternRule::new(
            r"^\s*(?:pub\s+)?const\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*enum\b",
            SymbolKind::Enum,
        ),
    ]
});

static SWIFT_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(
            r"^\s*(?:public|private|internal|open|fileprivate|static|\s)*func\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Function,
        ),
        PatternRule::new(
            r"^\s*(?:public|private|internal|open|final|\s)*(?:class|actor)\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Class,
        ),
        PatternRule::new(
            r"^\s*(?:public|private|internal|\s)*struct\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Struct,
        ),
        PatternRule::new(
            r"^\s*(?:public|private|internal|\s)*protocol\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Interface,
        ),
        PatternRule::new(
            r"^\s*(?:public|private|internal|\s)*enum\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Enum,
        ),
    ]
});

static NIX_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![PatternRule::new(
        r"^\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*=",
        SymbolKind::Property,
    )]
});

static TERRAFORM_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![PatternRule::new(
        r#"^\s*(?:resource|data|module|variable|output|provider|locals)\s+"([^"]+)""#,
        SymbolKind::Module,
    )]
});

static DOCKER_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(
            r"(?i)^\s*FROM\s+\S+(?:\s+AS\s+([A-Za-z0-9_.-]+))?",
            SymbolKind::Module,
        ),
        PatternRule::new(
            r"(?i)^\s*(?:ARG|ENV)\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Constant,
        ),
    ]
});

static YAML_TOML_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(r"^\s*\[+([A-Za-z0-9_.-]+)\]+", SymbolKind::Module),
        PatternRule::new(r"^([A-Za-z_][A-Za-z0-9_.-]*)\s*:", SymbolKind::Key),
    ]
});

static JSON_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![PatternRule::new(
        r#"^\s{0,4}"([^"]+)"\s*:"#,
        SymbolKind::Key,
    )]
});

static CSS_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(
            r"^\s*(@(?:media|keyframes|layer|mixin)\s+[^{;]+)",
            SymbolKind::Module,
        ),
        PatternRule::new(
            r"^\s*([.#][A-Za-z_-][A-Za-z0-9_-]*)\s*\{",
            SymbolKind::Property,
        ),
    ]
});

static HTML_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![PatternRule::new(
        r#"<[A-Za-z][A-Za-z0-9-]*[^>]*\bid=["']([^"']+)["']"#,
        SymbolKind::Property,
    )]
});

static MARKDOWN_RULES: LazyLock<Vec<PatternRule>> =
    LazyLock::new(|| vec![PatternRule::new(r"^#{1,6}\s+(.+)$", SymbolKind::Module)]);

static LATEX_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(
            r"\\(?:chapter|section|subsection|subsubsection)\*?\{([^}]+)\}",
            SymbolKind::Module,
        ),
        PatternRule::new(r"^\s*@\w+\{([^,]+),", SymbolKind::Key),
    ]
});

static SQL_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![PatternRule::new(
        r"(?i)^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:TABLE|VIEW|FUNCTION|PROCEDURE|INDEX|TRIGGER)\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z_][A-Za-z0-9_.]*)",
        SymbolKind::Struct,
    )]
});

static PROTO_GRAPHQL_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(
            r"^\s*(?:message|type|input|interface)\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Struct,
        ),
        PatternRule::new(
            r"^\s*(?:service|rpc|query|mutation)\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Function,
        ),
        PatternRule::new(r"^\s*enum\s+([A-Za-z_][A-Za-z0-9_]*)", SymbolKind::Enum),
    ]
});

static MAKE_CMAKE_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(
            r"(?i)^\s*(?:function|macro|add_executable|add_library)\s*\(\s*([A-Za-z_][A-Za-z0-9_.-]*)",
            SymbolKind::Function,
        ),
        PatternRule::new(
            r"^([A-Za-z_][A-Za-z0-9_.-]*)\s*:(?:[^=]|$)",
            SymbolKind::Module,
        ),
    ]
});

static FUNCTIONAL_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(
            r"^\s*(?:data|newtype|type|module)\s+([A-Za-z_][A-Za-z0-9_.]*)",
            SymbolKind::Struct,
        ),
        PatternRule::new(
            r"^\s*(?:let(?:\s+rec)?|val|fun)\s+([A-Za-z_][A-Za-z0-9_']*)",
            SymbolKind::Function,
        ),
        PatternRule::new(
            r"^([a-z_][A-Za-z0-9_']*)\s*(?:::|<-|\()",
            SymbolKind::Function,
        ),
    ]
});

static GENERIC_RULES: LazyLock<Vec<PatternRule>> = LazyLock::new(|| {
    vec![
        PatternRule::new(
            r"^\s*(?:fn|func|function|def)\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Function,
        ),
        PatternRule::new(
            r"^\s*(?:class|struct|enum|interface|module)\s+([A-Za-z_][A-Za-z0-9_]*)",
            SymbolKind::Struct,
        ),
    ]
});

fn rules_for(family: LanguageFamily) -> &'static [PatternRule] {
    match family {
        LanguageFamily::Rust => &RUST_RULES,
        LanguageFamily::CFamily => &C_RULES,
        LanguageFamily::Go => &GO_RULES,
        LanguageFamily::Python => &PYTHON_RULES,
        LanguageFamily::JsTs => &JSTS_RULES,
        LanguageFamily::CSharpJavaKotlin => &JVM_NET_RULES,
        LanguageFamily::RubyElixir => &RUBY_ELIXIR_RULES,
        LanguageFamily::Php => &PHP_RULES,
        LanguageFamily::Lua => &LUA_RULES,
        LanguageFamily::Shell => &SHELL_RULES,
        LanguageFamily::Zig => &ZIG_RULES,
        LanguageFamily::Swift => &SWIFT_RULES,
        LanguageFamily::Nix => &NIX_RULES,
        LanguageFamily::Terraform => &TERRAFORM_RULES,
        LanguageFamily::Dockerfile => &DOCKER_RULES,
        LanguageFamily::YamlToml => &YAML_TOML_RULES,
        LanguageFamily::Json => &JSON_RULES,
        LanguageFamily::Css => &CSS_RULES,
        LanguageFamily::Html => &HTML_RULES,
        LanguageFamily::Markdown => &MARKDOWN_RULES,
        LanguageFamily::Latex => &LATEX_RULES,
        LanguageFamily::Sql => &SQL_RULES,
        LanguageFamily::ProtoGraphql => &PROTO_GRAPHQL_RULES,
        LanguageFamily::MakeCmake => &MAKE_CMAKE_RULES,
        LanguageFamily::Functional => &FUNCTIONAL_RULES,
        LanguageFamily::Generic => &GENERIC_RULES,
    }
}

/// Extracts outline symbols from `source` using lightweight language-family rules.
#[must_use]
pub fn extract_outline(path: &Path, source: &str) -> Vec<OutlineSymbol> {
    let family = classify_path(path);
    let rules = rules_for(family);
    let mut symbols = Vec::new();

    for (line_idx, line) in source.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with("/*")
            || trimmed.starts_with('*')
        {
            continue;
        }
        if !matches!(
            family,
            LanguageFamily::Markdown | LanguageFamily::CFamily | LanguageFamily::Css
        ) && trimmed.starts_with('#')
        {
            continue;
        }

        for rule in rules {
            if let Some(caps) = rule.regex.captures(line)
                && let Some(m) = caps.get(1)
            {
                let name = m.as_str().trim().to_owned();
                if name.is_empty()
                    || matches!(
                        name.as_str(),
                        "if" | "for" | "while" | "switch" | "catch" | "return"
                    )
                {
                    continue;
                }
                symbols.push(OutlineSymbol {
                    name,
                    kind: rule.kind,
                    line: u32::try_from(line_idx).unwrap_or(u32::MAX),
                    col: u32::try_from(m.start()).unwrap_or(0),
                    detail: Some(trimmed.to_owned()),
                });
                break;
            }
        }
    }

    symbols
}

/// Convenience wrapper returning LSP `DocumentSymbol` items from the fallback outline parser.
#[must_use]
pub fn extract_document_symbols(path: &Path, source: &str) -> Vec<DocumentSymbol> {
    extract_outline(path, source)
        .iter()
        .map(OutlineSymbol::to_document_symbol)
        .collect()
}
