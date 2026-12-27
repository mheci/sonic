//! Typed JSON-RPC 2.0 and Language Server Protocol data models.

use crate::error::LspError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use url::Url;

/// JSON-RPC 2.0 protocol version string.
pub const JSONRPC_VERSION: &str = "2.0";

/// Outgoing or incoming JSON-RPC 2.0 request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcRequest {
    /// Always `"2.0"`.
    pub jsonrpc: String,
    /// Numeric request identifier.
    pub id: u64,
    /// LSP method name.
    pub method: String,
    /// Optional parameters object.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params: Option<Value>,
}

/// Outgoing or incoming JSON-RPC 2.0 notification (no `id`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcNotification {
    /// Always `"2.0"`.
    pub jsonrpc: String,
    /// LSP notification method name.
    pub method: String,
    /// Optional parameters object.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params: Option<Value>,
}

/// JSON-RPC 2.0 error object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcError {
    /// Numeric error code.
    pub code: i64,
    /// Human-readable message.
    pub message: String,
    /// Optional extra error payload.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

/// Incoming JSON-RPC 2.0 response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    /// Always `"2.0"`.
    pub jsonrpc: String,
    /// Matching request identifier.
    pub id: Value,
    /// Result payload when successful.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    /// Error payload when failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

/// Zero-based line and UTF-16 character position in a text document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Position {
    /// Zero-based line index.
    pub line: u32,
    /// Zero-based character offset.
    pub character: u32,
}

/// Range in a text document expressed as start (inclusive) and end (exclusive) positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Range {
    /// Range start position.
    pub start: Position,
    /// Range end position.
    pub end: Position,
}

/// Location inside a resource (`uri` + `range`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Location {
    /// Document `file://` URI.
    pub uri: String,
    /// Target span inside the document.
    pub range: Range,
}

/// LSP `LocationLink` response variant returned by some servers for `textDocument/definition`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LocationLink {
    /// Target document URI.
    pub target_uri: String,
    /// Full target range.
    pub target_range: Range,
    /// Narrower selection range of the target symbol.
    pub target_selection_range: Range,
}

/// Identifies a text document by URI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextDocumentIdentifier {
    /// Document URI.
    pub uri: String,
}

/// Identifies a specific version of a text document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VersionedTextDocumentIdentifier {
    /// Document URI.
    pub uri: String,
    /// Monotonically increasing document version.
    pub version: i32,
}

/// Full document payload for `textDocument/didOpen`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextDocumentItem {
    /// Document URI.
    pub uri: String,
    /// LSP language ID (e.g. `"rust"`, `"cpp"`).
    pub language_id: String,
    /// Initial document version.
    pub version: i32,
    /// Complete document contents.
    pub text: String,
}

/// Incremental or full-document change event for `textDocument/didChange`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextDocumentContentChangeEvent {
    /// Optional range replaced (None indicates full document replacement).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub range: Option<Range>,
    /// Replacement text.
    pub text: String,
}

/// LSP `SymbolKind` numeric codes (standard LSP 3.17 values).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum SymbolKind {
    /// File = 1.
    File = 1,
    /// Module = 2.
    Module = 2,
    /// Namespace = 3.
    Namespace = 3,
    /// Package = 4.
    Package = 4,
    /// Class = 5.
    Class = 5,
    /// Method = 6.
    Method = 6,
    /// Property = 7.
    Property = 7,
    /// Field = 8.
    Field = 8,
    /// Constructor = 9.
    Constructor = 9,
    /// Enum = 10.
    Enum = 10,
    /// Interface = 11.
    Interface = 11,
    /// Function = 12.
    Function = 12,
    /// Variable = 13.
    Variable = 13,
    /// Constant = 14.
    Constant = 14,
    /// String = 15.
    String = 15,
    /// Number = 16.
    Number = 16,
    /// Boolean = 17.
    Boolean = 17,
    /// Array = 18.
    Array = 18,
    /// Object = 19.
    Object = 19,
    /// Key = 20.
    Key = 20,
    /// Null = 21.
    Null = 21,
    /// EnumMember = 22.
    EnumMember = 22,
    /// Struct = 23.
    Struct = 23,
    /// Event = 24.
    Event = 24,
    /// Operator = 25.
    Operator = 25,
    /// TypeParameter = 26.
    TypeParameter = 26,
}

impl SymbolKind {
    /// Converts a raw LSP integer symbol kind to `SymbolKind`.
    #[must_use]
    pub const fn from_u32(code: u32) -> Self {
        match code {
            1 => Self::File,
            2 => Self::Module,
            3 => Self::Namespace,
            4 => Self::Package,
            5 => Self::Class,
            6 => Self::Method,
            7 => Self::Property,
            8 => Self::Field,
            9 => Self::Constructor,
            10 => Self::Enum,
            11 => Self::Interface,
            12 => Self::Function,
            13 => Self::Variable,
            14 => Self::Constant,
            15 => Self::String,
            16 => Self::Number,
            17 => Self::Boolean,
            18 => Self::Array,
            19 => Self::Object,
            20 => Self::Key,
            21 => Self::Null,
            22 => Self::EnumMember,
            23 => Self::Struct,
            24 => Self::Event,
            25 => Self::Operator,
            26 => Self::TypeParameter,
            _ => Self::Variable,
        }
    }
}

/// Hierarchical symbol returned by `textDocument/documentSymbol`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DocumentSymbol {
    /// Symbol name.
    pub name: String,
    /// Optional detail signature/type.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// LSP numeric `SymbolKind` (1..=26).
    pub kind: u32,
    /// Enclosing symbol range.
    pub range: Range,
    /// Narrower selection range for the symbol identifier.
    pub selection_range: Range,
    /// Nested child symbols.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<DocumentSymbol>,
}

/// Flat symbol returned by `workspace/symbol` (or legacy `textDocument/documentSymbol`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SymbolInformation {
    /// Symbol name.
    pub name: String,
    /// LSP numeric `SymbolKind` (1..=26).
    pub kind: u32,
    /// Location of the symbol.
    pub location: Location,
    /// Optional enclosing container symbol name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub container_name: Option<String>,
}

/// Text replacement edit within a document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextEdit {
    /// Range to replace.
    pub range: Range,
    /// Replacement text.
    pub new_text: String,
}

/// Workspace-wide edit returned by `textDocument/rename` or `textDocument/codeAction`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkspaceEdit {
    /// Map of document URI to list of text edits.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub changes: BTreeMap<String, Vec<TextEdit>>,
}

/// Diagnostic severity values per LSP 3.17.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum LspDiagnosticSeverity {
    /// Error = 1.
    Error = 1,
    /// Warning = 2.
    Warning = 2,
    /// Information = 3.
    Information = 3,
    /// Hint = 4.
    Hint = 4,
}

/// Diagnostic published by a language server via `textDocument/publishDiagnostics`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LspDiagnostic {
    /// Diagnostic range.
    pub range: Range,
    /// Numeric severity (`1` = error, `2` = warning, `3` = info, `4` = hint).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub severity: Option<u32>,
    /// Diagnostic code (string or integer in LSP).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<Value>,
    /// Source tool/server name (e.g. `"rust-analyzer"`, `"clangd"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Human-readable diagnostic message.
    pub message: String,
}

/// Payload for `textDocument/publishDiagnostics` notification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PublishDiagnosticsParams {
    /// Document URI.
    pub uri: String,
    /// Optional document version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<i32>,
    /// Current diagnostics for the document.
    pub diagnostics: Vec<LspDiagnostic>,
}

/// Code action returned by `textDocument/codeAction`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CodeAction {
    /// Display title for the action.
    pub title: String,
    /// Optional action kind (e.g. `"quickfix"`, `"refactor.extract"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// Optional workspace edit applied by the action.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit: Option<WorkspaceEdit>,
    /// Optional preferred quick-fix flag.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_preferred: Option<bool>,
}

/// Hover result returned by `textDocument/hover`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hover {
    /// Markup/markdown/plain content payload.
    pub contents: Value,
    /// Optional highlighted range.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<Range>,
}

impl Hover {
    /// Extracts human-readable text from `Hover.contents` regardless of LSP variant shape.
    #[must_use]
    pub fn plain_text(&self) -> String {
        match &self.contents {
            Value::String(s) => s.clone(),
            Value::Object(map) => map
                .get("value")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| self.contents.to_string()),
            Value::Array(items) => items
                .iter()
                .map(|item| match item {
                    Value::String(s) => s.clone(),
                    Value::Object(map) => map
                        .get("value")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .unwrap_or_else(|| item.to_string()),
                    other => other.to_string(),
                })
                .collect::<Vec<_>>()
                .join("\n"),
            other => other.to_string(),
        }
    }
}

/// Inlay hint returned by `textDocument/inlayHint`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InlayHint {
    /// Document position where the hint is rendered.
    pub position: Position,
    /// Label string or label-part array.
    pub label: Value,
    /// Hint kind (`1` = Type, `2` = Parameter).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<u32>,
    /// Render padding before hint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub padding_left: Option<bool>,
    /// Render padding after hint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub padding_right: Option<bool>,
}

impl InlayHint {
    /// Extracts the rendered text of an inlay hint label.
    #[must_use]
    pub fn label_text(&self) -> String {
        match &self.label {
            Value::String(s) => s.clone(),
            Value::Array(parts) => parts
                .iter()
                .filter_map(|p| p.get("value").and_then(Value::as_str))
                .collect::<String>(),
            other => other.to_string(),
        }
    }
}

/// Server metadata returned in `InitializeResult`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerInfo {
    /// Name of the language server.
    pub name: String,
    /// Optional version string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
}

/// Response payload from `initialize`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InitializeResult {
    /// Raw server capabilities object.
    #[serde(default)]
    pub capabilities: Value,
    /// Optional server identification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_info: Option<ServerInfo>,
}

/// Converts a filesystem path into a canonical `file://` URI string.
pub fn path_to_file_uri(path: &Path) -> Result<String, LspError> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    Url::from_file_path(&abs)
        .map(|u| u.to_string())
        .map_err(|()| LspError::InvalidUri {
            path: abs.display().to_string(),
            reason: "could not construct file:// URL".to_owned(),
        })
}

/// Converts a `file://` URI string back into a local filesystem `PathBuf`.
pub fn file_uri_to_path(uri: &str) -> Result<PathBuf, LspError> {
    let parsed = Url::parse(uri).map_err(|err| LspError::InvalidUri {
        path: uri.to_owned(),
        reason: err.to_string(),
    })?;
    parsed.to_file_path().map_err(|()| LspError::InvalidUri {
        path: uri.to_owned(),
        reason: "URL is not a local file:// URI".to_owned(),
    })
}
