//! Built-in catalog of managed Language Server Protocol servers.

use serde::Serialize;
use std::path::Path;

/// Specification for a built-in language server in Sonic's managed LSP catalog.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ServerSpec {
    /// Canonical identifier (e.g. `"rust-analyzer"`, `"clangd"`).
    pub id: &'static str,
    /// Alternate names/aliases accepted in `.sonic/lsp.toml` or CLI lookups.
    pub aliases: &'static [&'static str],
    /// Primary executable name to search on `PATH`.
    pub binary: &'static str,
    /// Fallback executable names if the primary binary is not installed.
    pub fallback_binaries: &'static [&'static str],
    /// Default command-line arguments passed when spawning the server.
    pub default_args: &'static [&'static str],
    /// LSP `languageId` strings handled by this server.
    pub language_ids: &'static [&'static str],
    /// File extensions (lowercase, without leading dot) handled by this server.
    pub extensions: &'static [&'static str],
    /// Exact filenames (case-sensitive or basename match) handled by this server.
    pub filenames: &'static [&'static str],
    /// Project root marker files/directories used for workspace root detection.
    pub root_markers: &'static [&'static str],
    /// Recommended install command for users or managed installation.
    pub install_cmd: &'static str,
    /// Version-pinned install command template (`{version}` placeholder).
    pub pin_cmd: &'static str,
    /// Flag passed to probe the installed server version.
    pub version_arg: &'static str,
}

impl ServerSpec {
    /// Returns all candidate binary names in priority order (primary first, then fallbacks).
    #[must_use]
    pub fn candidate_binaries(&self) -> Vec<&'static str> {
        let mut bins = Vec::with_capacity(1 + self.fallback_binaries.len());
        bins.push(self.binary);
        bins.extend_from_slice(self.fallback_binaries);
        bins
    }

    /// Returns whether this server matches a given canonical ID or alias (case-insensitive).
    #[must_use]
    pub fn matches_name(&self, name: &str) -> bool {
        self.id.eq_ignore_ascii_case(name)
            || self
                .aliases
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(name))
    }

    /// Returns whether this server handles a file path based on filename or extension.
    #[must_use]
    pub fn matches_path(&self, path: &Path) -> bool {
        if let Some(file_name) = path.file_name().and_then(|n| n.to_str()) {
            for candidate in self.filenames {
                if file_name == *candidate
                    || file_name.starts_with(&format!("{candidate}."))
                    || file_name.ends_with(&format!(".{candidate}"))
                {
                    return true;
                }
            }
        }
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            let lower = ext.to_ascii_lowercase();
            return self.extensions.iter().any(|e| *e == lower);
        }
        false
    }

    /// Infers the best LSP `languageId` for a file path handled by this server.
    #[must_use]
    pub fn language_id_for_path(&self, path: &Path) -> &'static str {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        match (self.id, ext.as_deref()) {
            ("clangd", Some("c")) => "c",
            ("clangd", Some("m")) => "objective-c",
            ("clangd", Some("mm")) => "objective-cpp",
            ("clangd", Some("cu" | "cuh")) => "cuda-cpp",
            ("clangd", _) => "cpp",
            ("typescript-language-server", Some("ts" | "mts" | "cts")) => "typescript",
            ("typescript-language-server", Some("tsx")) => "typescriptreact",
            ("typescript-language-server", Some("jsx")) => "javascriptreact",
            ("typescript-language-server", Some("js" | "mjs" | "cjs")) => "javascript",
            ("css-languageserver", Some("scss")) => "scss",
            ("css-languageserver", Some("less")) => "less",
            ("css-languageserver", _) => "css",
            ("vscode-json-languageserver", Some("jsonc")) => "jsonc",
            ("vscode-json-languageserver", _) => "json",
            ("texlab", Some("bib")) => "bibtex",
            ("texlab", _) => "latex",
            _ => self.language_ids.first().copied().unwrap_or("plaintext"),
        }
    }
}

/// Complete built-in catalog of 20 managed language servers.
pub const BUILTIN_SERVERS: &[ServerSpec] = &[
    ServerSpec {
        id: "clangd",
        aliases: &["c", "cpp", "c++", "cuda"],
        binary: "clangd",
        fallback_binaries: &["clangd-19", "clangd-18", "clangd-17"],
        default_args: &[
            "--background-index",
            "--clang-tidy",
            "--header-insertion=iwyu",
        ],
        language_ids: &["c", "cpp", "objective-c", "objective-cpp", "cuda-cpp"],
        extensions: &[
            "c", "h", "cc", "cpp", "cxx", "hh", "hpp", "hxx", "ipp", "tpp", "m", "mm", "cu", "cuh",
        ],
        filenames: &[],
        root_markers: &[
            "compile_commands.json",
            "compile_flags.txt",
            ".clangd",
            "CMakeLists.txt",
            "meson.build",
        ],
        install_cmd: "winget install LLVM.LLVM",
        pin_cmd: "winget install LLVM.LLVM --version {version}",
        version_arg: "--version",
    },
    ServerSpec {
        id: "rust-analyzer",
        aliases: &["rust", "ra"],
        binary: "rust-analyzer",
        fallback_binaries: &[],
        default_args: &[],
        language_ids: &["rust"],
        extensions: &["rs"],
        filenames: &[],
        root_markers: &["Cargo.toml", "rust-project.json"],
        install_cmd: "rustup component add rust-analyzer",
        pin_cmd: "rustup component add rust-analyzer --toolchain {version}",
        version_arg: "--version",
    },
    ServerSpec {
        id: "gopls",
        aliases: &["go", "golang"],
        binary: "gopls",
        fallback_binaries: &[],
        default_args: &["serve"],
        language_ids: &["go", "gomod", "gowork", "gotmpl"],
        extensions: &["go"],
        filenames: &["go.mod", "go.work"],
        root_markers: &["go.work", "go.mod"],
        install_cmd: "go install golang.org/x/tools/gopls@latest",
        pin_cmd: "go install golang.org/x/tools/gopls@v{version}",
        version_arg: "version",
    },
    ServerSpec {
        id: "pyright",
        aliases: &["pyright-langserver", "basedpyright", "python"],
        binary: "pyright-langserver",
        fallback_binaries: &["basedpyright-langserver", "pyright"],
        default_args: &["--stdio"],
        language_ids: &["python"],
        extensions: &["py", "pyi", "pyw"],
        filenames: &[],
        root_markers: &[
            "pyrightconfig.json",
            "pyproject.toml",
            "setup.py",
            "setup.cfg",
            "requirements.txt",
        ],
        install_cmd: "npm install -g pyright",
        pin_cmd: "npm install -g pyright@{version}",
        version_arg: "--version",
    },
    ServerSpec {
        id: "typescript-language-server",
        aliases: &["tsserver", "ts_ls", "typescript", "javascript"],
        binary: "typescript-language-server",
        fallback_binaries: &["tsserver"],
        default_args: &["--stdio"],
        language_ids: &[
            "typescript",
            "typescriptreact",
            "javascript",
            "javascriptreact",
        ],
        extensions: &["ts", "tsx", "mts", "cts", "js", "jsx", "mjs", "cjs"],
        filenames: &[],
        root_markers: &["tsconfig.json", "jsconfig.json", "package.json"],
        install_cmd: "npm install -g typescript typescript-language-server",
        pin_cmd: "npm install -g typescript typescript-language-server@{version}",
        version_arg: "--version",
    },
    ServerSpec {
        id: "csharp-ls",
        aliases: &["OmniSharp", "omnisharp", "csharp", "cs"],
        binary: "csharp-ls",
        fallback_binaries: &["OmniSharp", "omnisharp"],
        default_args: &[],
        language_ids: &["csharp"],
        extensions: &["cs", "csx"],
        filenames: &[],
        root_markers: &["global.json", "Directory.Build.props", ".sln", ".csproj"],
        install_cmd: "dotnet tool install --global csharp-ls",
        pin_cmd: "dotnet tool install --global csharp-ls --version {version}",
        version_arg: "--version",
    },
    ServerSpec {
        id: "jdtls",
        aliases: &["eclipse.jdt.ls", "java"],
        binary: "jdtls",
        fallback_binaries: &[],
        default_args: &[],
        language_ids: &["java"],
        extensions: &["java"],
        filenames: &[],
        root_markers: &[
            "pom.xml",
            "build.gradle",
            "build.gradle.kts",
            "settings.gradle",
            "settings.gradle.kts",
        ],
        install_cmd: "brew install jdtls",
        pin_cmd: "mise use -g jdtls@{version}",
        version_arg: "--version",
    },
    ServerSpec {
        id: "lua-language-server",
        aliases: &["lua_ls", "sumneko_lua", "lua"],
        binary: "lua-language-server",
        fallback_binaries: &[],
        default_args: &[],
        language_ids: &["lua"],
        extensions: &["lua"],
        filenames: &[],
        root_markers: &[".luarc.json", ".luarc.jsonc", ".stylua.toml", "stylua.toml"],
        install_cmd: "winget install LuaLS.lua-language-server",
        pin_cmd: "winget install LuaLS.lua-language-server --version {version}",
        version_arg: "--version",
    },
    ServerSpec {
        id: "bash-language-server",
        aliases: &["bashls", "bash", "sh", "shell"],
        binary: "bash-language-server",
        fallback_binaries: &[],
        default_args: &["start"],
        language_ids: &["shellscript", "sh", "bash"],
        extensions: &["sh", "bash", "zsh", "ksh"],
        filenames: &[".bashrc", ".zshrc", ".profile"],
        root_markers: &[".git", ".shellcheckrc"],
        install_cmd: "npm install -g bash-language-server",
        pin_cmd: "npm install -g bash-language-server@{version}",
        version_arg: "--version",
    },
    ServerSpec {
        id: "yaml-language-server",
        aliases: &["yamlls", "yaml"],
        binary: "yaml-language-server",
        fallback_binaries: &[],
        default_args: &["--stdio"],
        language_ids: &["yaml"],
        extensions: &["yaml", "yml"],
        filenames: &[],
        root_markers: &[".git", ".yamllint", ".yamllint.yaml"],
        install_cmd: "npm install -g yaml-language-server",
        pin_cmd: "npm install -g yaml-language-server@{version}",
        version_arg: "--version",
    },
    ServerSpec {
        id: "vscode-json-languageserver",
        aliases: &["jsonls", "vscode-json-language-server", "json"],
        binary: "vscode-json-language-server",
        fallback_binaries: &["vscode-json-languageserver"],
        default_args: &["--stdio"],
        language_ids: &["json", "jsonc"],
        extensions: &["json", "jsonc"],
        filenames: &[],
        root_markers: &["package.json", ".git"],
        install_cmd: "npm install -g vscode-langservers-extracted",
        pin_cmd: "npm install -g vscode-langservers-extracted@{version}",
        version_arg: "--version",
    },
    ServerSpec {
        id: "html-languageserver",
        aliases: &[
            "html",
            "vscode-html-language-server",
            "vscode-html-languageserver",
        ],
        binary: "vscode-html-language-server",
        fallback_binaries: &["html-languageserver", "vscode-html-languageserver"],
        default_args: &["--stdio"],
        language_ids: &["html"],
        extensions: &["html", "htm"],
        filenames: &[],
        root_markers: &["package.json", ".git"],
        install_cmd: "npm install -g vscode-langservers-extracted",
        pin_cmd: "npm install -g vscode-langservers-extracted@{version}",
        version_arg: "--version",
    },
    ServerSpec {
        id: "css-languageserver",
        aliases: &[
            "cssls",
            "vscode-css-language-server",
            "vscode-css-languageserver",
            "css",
        ],
        binary: "vscode-css-language-server",
        fallback_binaries: &["css-languageserver", "vscode-css-languageserver"],
        default_args: &["--stdio"],
        language_ids: &["css", "scss", "less"],
        extensions: &["css", "scss", "less"],
        filenames: &[],
        root_markers: &["package.json", ".git"],
        install_cmd: "npm install -g vscode-langservers-extracted",
        pin_cmd: "npm install -g vscode-langservers-extracted@{version}",
        version_arg: "--version",
    },
    ServerSpec {
        id: "texlab",
        aliases: &["latex", "tex"],
        binary: "texlab",
        fallback_binaries: &[],
        default_args: &[],
        language_ids: &["latex", "bibtex", "tex"],
        extensions: &["tex", "bib", "sty", "cls"],
        filenames: &[".latexmkrc", "latexmkrc"],
        root_markers: &[".latexmkrc", "latexmkrc", ".texlabroot", "Tectonic.toml"],
        install_cmd: "cargo install --locked texlab",
        pin_cmd: "cargo install --locked texlab --version {version}",
        version_arg: "--version",
    },
    ServerSpec {
        id: "nixd",
        aliases: &["nix", "nil"],
        binary: "nixd",
        fallback_binaries: &["nil"],
        default_args: &[],
        language_ids: &["nix"],
        extensions: &["nix"],
        filenames: &[],
        root_markers: &["flake.nix", "devenv.nix", "shell.nix", "default.nix"],
        install_cmd: "nix profile install nixpkgs#nixd",
        pin_cmd: "nix profile install github:nix-community/nixd/{version}",
        version_arg: "--version",
    },
    ServerSpec {
        id: "terraform-ls",
        aliases: &["terraformls", "terraform", "tf", "hcl"],
        binary: "terraform-ls",
        fallback_binaries: &[],
        default_args: &["serve"],
        language_ids: &["terraform", "terraform-vars", "hcl"],
        extensions: &["tf", "tfvars", "hcl"],
        filenames: &[],
        root_markers: &[".terraform", ".terraform.lock.hcl", "main.tf"],
        install_cmd: "winget install Hashicorp.TerraformLS",
        pin_cmd: "winget install Hashicorp.TerraformLS --version {version}",
        version_arg: "version",
    },
    ServerSpec {
        id: "dockerfile-language-server",
        aliases: &["dockerls", "docker-langserver", "dockerfile"],
        binary: "docker-langserver",
        fallback_binaries: &["dockerfile-language-server"],
        default_args: &["--stdio"],
        language_ids: &["dockerfile"],
        extensions: &["dockerfile"],
        filenames: &["Dockerfile", "Containerfile"],
        root_markers: &[
            "Dockerfile",
            "Containerfile",
            "compose.yaml",
            "docker-compose.yml",
        ],
        install_cmd: "npm install -g dockerfile-language-server-nodejs",
        pin_cmd: "npm install -g dockerfile-language-server-nodejs@{version}",
        version_arg: "--version",
    },
    ServerSpec {
        id: "svelte-language-server",
        aliases: &["svelte", "svelteserver"],
        binary: "svelteserver",
        fallback_binaries: &["svelte-language-server"],
        default_args: &["--stdio"],
        language_ids: &["svelte"],
        extensions: &["svelte"],
        filenames: &[],
        root_markers: &["svelte.config.js", "svelte.config.ts", "package.json"],
        install_cmd: "npm install -g svelte-language-server",
        pin_cmd: "npm install -g svelte-language-server@{version}",
        version_arg: "--version",
    },
    ServerSpec {
        id: "astro-language-server",
        aliases: &["astro", "astro-ls"],
        binary: "astro-ls",
        fallback_binaries: &["astro-language-server"],
        default_args: &["--stdio"],
        language_ids: &["astro"],
        extensions: &["astro"],
        filenames: &[],
        root_markers: &["astro.config.mjs", "astro.config.ts", "package.json"],
        install_cmd: "npm install -g @astrojs/language-server",
        pin_cmd: "npm install -g @astrojs/language-server@{version}",
        version_arg: "--version",
    },
    ServerSpec {
        id: "kotlin-language-server",
        aliases: &["kotlin_language_server", "kotlin", "kt"],
        binary: "kotlin-language-server",
        fallback_binaries: &[],
        default_args: &[],
        language_ids: &["kotlin"],
        extensions: &["kt", "kts"],
        filenames: &[],
        root_markers: &[
            "settings.gradle.kts",
            "settings.gradle",
            "build.gradle.kts",
            "pom.xml",
        ],
        install_cmd: "brew install kotlin-language-server",
        pin_cmd: "mise use -g kotlin-language-server@{version}",
        version_arg: "--version",
    },
];

/// Read-only view over the built-in language server catalog with lookup helpers.
#[derive(Debug, Default, Clone)]
pub struct ServerCatalog;

impl ServerCatalog {
    /// Creates a new catalog handle.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Returns all built-in language server specifications.
    #[must_use]
    pub const fn all(&self) -> &'static [ServerSpec] {
        BUILTIN_SERVERS
    }

    /// Looks up a server specification by canonical ID or alias.
    #[must_use]
    pub fn find_by_name(&self, name: &str) -> Option<&'static ServerSpec> {
        BUILTIN_SERVERS.iter().find(|spec| spec.matches_name(name))
    }

    /// Looks up a server specification for a given file path (by filename or extension).
    #[must_use]
    pub fn find_for_path(&self, path: &Path) -> Option<&'static ServerSpec> {
        BUILTIN_SERVERS.iter().find(|spec| spec.matches_path(path))
    }

    /// Looks up a server specification by LSP `languageId`.
    #[must_use]
    pub fn find_by_language_id(&self, language_id: &str) -> Option<&'static ServerSpec> {
        BUILTIN_SERVERS.iter().find(|spec| {
            spec.language_ids
                .iter()
                .any(|id| id.eq_ignore_ascii_case(language_id))
        })
    }
}
