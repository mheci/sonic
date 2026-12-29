//! Interactive local Terminal UI / rich REPL (`sonic tui`).
//!
//! Features:
//! - Strictly local loopback inference (`127.0.0.1:11435` by default)
//! - Streaming token output with real-time `tok/s` status footer
//! - Full OpenCode + Hermes slash command suite:
//!   `/model`, `/autotune`, `/compact`, `/btw`, `/skills`, `/memory`, `/stats`,
//!   `/clear`, `/help`, `/quit`

use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use futures::StreamExt;
use sonic_agent::hermes::HermesContextCompressor;
use sonic_agent::{SONIC_LOCAL_BASE_URL, SkillManager, estimate_tokens};
use sonic_agentd::HardwareProfile;
use sonic_protocol::{
    ChatCompletionRequest, ChatMessage, EngineClient, EngineClientConfig, MessageContent,
};

use crate::CliError;
use crate::acp::validate_loopback_server_url;
use crate::ops_commands::{
    MemoryScopeArg, append_memory_entry, apply_autotune_plan_to_config, compute_autotune_plan,
    load_sonic_config, load_stats_report, read_memory_scope, save_sonic_config,
};

/// Launch options for `sonic tui`.
#[derive(Debug, Clone)]
pub struct TuiOptions {
    pub workspace: PathBuf,
    pub home_dir: Option<PathBuf>,
    pub model: Option<String>,
    pub ctx: Option<u32>,
    pub enable_thinking: Option<bool>,
    pub server_url: Option<String>,
}

struct TuiSession {
    workspace: PathBuf,
    home_dir: Option<PathBuf>,
    server_url: String,
    model: String,
    ctx_k: u32,
    enable_thinking: bool,
    history: Vec<ChatMessage>,
    turns: usize,
    tokens_generated: u64,
    speed_sum: f64,
    speed_samples: usize,
    peak_tok_per_sec: f64,
}

impl TuiSession {
    fn new(opts: &TuiOptions) -> Result<Self, CliError> {
        let cfg = load_sonic_config(&opts.workspace, opts.home_dir.as_deref());
        let raw_url = opts
            .server_url
            .as_deref()
            .unwrap_or(if cfg.engine.server_url.is_empty() {
                SONIC_LOCAL_BASE_URL
            } else {
                cfg.engine.server_url.as_str()
            });
        let server_url = validate_loopback_server_url(raw_url)?;
        let model = opts
            .model
            .clone()
            .filter(|m| !m.trim().is_empty())
            .or_else(|| {
                if cfg.engine.default_model.trim().is_empty() {
                    None
                } else {
                    Some(cfg.engine.default_model.clone())
                }
            })
            .unwrap_or_else(|| "gemma-4-e4b".to_owned());
        let ctx_k = match opts.ctx {
            Some(v) if v >= 1024 => (v / 1024).clamp(4, 256),
            Some(v) => v.clamp(4, 256),
            None => cfg.engine.context_window_k.clamp(4, 256),
        };
        let enable_thinking = opts.enable_thinking.unwrap_or(cfg.engine.enable_thinking);
        let mut sess = Self {
            workspace: opts.workspace.clone(),
            home_dir: opts.home_dir.clone(),
            server_url,
            model,
            ctx_k,
            enable_thinking,
            history: Vec::new(),
            turns: 0,
            tokens_generated: 0,
            speed_sum: 0.0,
            speed_samples: 0,
            peak_tok_per_sec: 0.0,
        };
        sess.reset_history();
        Ok(sess)
    }

    fn system_prompt(&self) -> String {
        if self.enable_thinking {
            "You are Sonic, a local-first GPU-accelerated coding assistant. Answer concisely and accurately.".to_owned()
        } else {
            "You are Sonic, a local-first GPU-accelerated coding assistant. Thinking mode is OFF: reply directly without <think> blocks.".to_owned()
        }
    }

    fn reset_history(&mut self) {
        self.history.clear();
        self.history.push(ChatMessage::system(self.system_prompt()));
    }

    fn estimated_context_tokens(&self) -> usize {
        self.history
            .iter()
            .map(|m| match &m.content {
                Some(MessageContent::Text(t)) => estimate_tokens(t),
                Some(MessageContent::Parts(parts)) => parts.len() * 64,
                None => 0,
            })
            .sum()
    }

    fn avg_tok_per_sec(&self) -> f64 {
        if self.speed_samples == 0 {
            0.0
        } else {
            self.speed_sum / self.speed_samples as f64
        }
    }

    fn compact_history(&mut self) -> (usize, usize, usize, usize) {
        let before_msgs = self.history.len();
        let compressor = HermesContextCompressor::with_context_window_k(self.ctx_k);
        let outcome = compressor.compress_force(&self.history);
        self.history = outcome.messages;
        (
            before_msgs,
            self.history.len(),
            outcome.tokens_before,
            outcome.tokens_after,
        )
    }

    async fn stream_completion<W: Write>(
        &mut self,
        messages: Vec<ChatMessage>,
        writer: &mut W,
        label: &str,
        record_history: bool,
    ) -> Result<(), CliError> {
        let client = EngineClient::new(EngineClientConfig {
            base_url: self.server_url.clone(),
            ..EngineClientConfig::default()
        })?;
        let req = ChatCompletionRequest {
            model: self.model.clone(),
            messages,
            temperature: Some(0.0),
            max_tokens: Some(4096),
            stream: Some(true),
            kv_prefix_slot: Some("sonic-tui".to_owned()),
            enable_thinking: Some(self.enable_thinking),
            ..ChatCompletionRequest::default()
        };

        let started = Instant::now();
        let mut stream = match client.chat_completions_stream(&req).await {
            Ok(s) => s,
            Err(err) => {
                writeln!(
                    writer,
                    "[local server offline at {}] {err}\n  Tip: start local services with `sonic service start`.",
                    self.server_url
                )?;
                writer.flush()?;
                return Ok(());
            }
        };

        write!(writer, "{label}> ")?;
        writer.flush()?;

        let mut reply = String::new();
        let mut streamed_chunks: u64 = 0;
        let mut usage_tokens: Option<u64> = None;
        let mut final_timings: Option<sonic_protocol::CompletionTimings> = None;

        while let Some(chunk_res) = stream.next().await {
            match chunk_res {
                Ok(chunk) => {
                    if let Some(usage) = chunk.usage
                        && usage.completion_tokens > 0
                    {
                        usage_tokens = Some(u64::from(usage.completion_tokens));
                    }
                    if let Some(timings) = chunk.timings {
                        final_timings = Some(timings);
                    }
                    if let Some(choice) = chunk.choices.first()
                        && let Some(ref txt) = choice.delta.content
                        && !txt.is_empty()
                    {
                        reply.push_str(txt);
                        streamed_chunks = streamed_chunks.saturating_add(1);
                        write!(writer, "{txt}")?;
                        writer.flush()?;
                    }
                }
                Err(err) => {
                    writeln!(writer, "\n[stream interrupted: {err}]")?;
                    writer.flush()?;
                    break;
                }
            }
        }
        writeln!(writer)?;

        let tokens = usage_tokens.unwrap_or(streamed_chunks);
        let elapsed = started.elapsed().as_secs_f64().max(0.001);
        let tps = final_timings
            .as_ref()
            .map(|t| t.predicted_per_second)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or_else(|| tokens as f64 / elapsed);
        if tokens > 0 {
            self.tokens_generated = self.tokens_generated.saturating_add(tokens);
            self.speed_sum += tps;
            self.speed_samples += 1;
            if tps > self.peak_tok_per_sec {
                self.peak_tok_per_sec = tps;
            }
        }
        if record_history && !reply.is_empty() {
            self.history.push(ChatMessage::assistant(reply));
            self.turns += 1;
        }

        let ctx_used = self.estimated_context_tokens();
        let ctx_max = usize::try_from(self.ctx_k).unwrap_or(128) * 1024;
        let eagle_suffix = final_timings
            .as_ref()
            .filter(|t| t.eagle_tau.is_finite() && t.eagle_tau > 1.0)
            .map(|t| format!(" | eagle tau={:.2}", t.eagle_tau))
            .unwrap_or_default();
        writeln!(
            writer,
            "  [{} | +{} tok | {:.1} tok/s{} | ctx {}/{} | thinking:{}]",
            self.model,
            tokens,
            tps,
            eagle_suffix,
            ctx_used,
            ctx_max,
            if self.enable_thinking { "on" } else { "off" }
        )?;
        writer.flush()?;
        Ok(())
    }
}

/// Runs the interactive `sonic tui` on standard stdin/stdout.
pub async fn run_tui(opts: TuiOptions) -> Result<(), CliError> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    run_tui_with_io(opts, stdin.lock(), stdout.lock()).await
}

/// Runs `sonic tui` over injectable reader/writer streams for deterministic testing.
pub async fn run_tui_with_io<R: BufRead, W: Write>(
    opts: TuiOptions,
    reader: R,
    mut writer: W,
) -> Result<(), CliError> {
    let mut sess = TuiSession::new(&opts)?;

    writeln!(
        writer,
        "Sonic TUI {} | model={} | ctx={}K | thinking={} | endpoint={}",
        env!("CARGO_PKG_VERSION"),
        sess.model,
        sess.ctx_k,
        if sess.enable_thinking { "on" } else { "off" },
        sess.server_url
    )?;
    writeln!(
        writer,
        "Workspace: {} | Commands: /model /autotune /compact /btw /skills /memory /stats /clear /help /quit",
        sess.workspace.display()
    )?;
    writer.flush()?;

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if matches!(trimmed, "/quit" | "/exit" | "quit" | "exit") {
            writeln!(
                writer,
                "Bye! Session summary: {} turn(s), {} tok, avg {:.1} tok/s.",
                sess.turns,
                sess.tokens_generated,
                sess.avg_tok_per_sec()
            )?;
            writer.flush()?;
            break;
        }

        if trimmed == "/help" {
            writeln!(writer, "Sonic TUI Slash Commands:")?;
            writeln!(
                writer,
                "  /model [name]                  Show or switch active local model"
            )?;
            writeln!(
                writer,
                "  /autotune [path] [--apply]     Inspect model + GPU and tune defaults"
            )?;
            writeln!(
                writer,
                "  /compact                       Compact older session turns to save KV/context"
            )?;
            writeln!(
                writer,
                "  /btw <question>                Ask a side question without polluting history"
            )?;
            writeln!(
                writer,
                "  /skills [query]                List or filter installed SKILL.md skills"
            )?;
            writeln!(
                writer,
                "  /memory [show|add|user <txt>]  View or add guarded Hermes memory entries"
            )?;
            writeln!(
                writer,
                "  /stats                         Show local session & TUI throughput stats"
            )?;
            writeln!(
                writer,
                "  /clear                         Clear conversation history"
            )?;
            writeln!(writer, "  /help                          Show this help")?;
            writeln!(writer, "  /quit                          Exit Sonic TUI")?;
            writer.flush()?;
            continue;
        }

        if trimmed == "/clear" {
            let cleared = sess.history.len().saturating_sub(1);
            sess.reset_history();
            writeln!(writer, "Cleared {cleared} message(s) from session history.")?;
            writer.flush()?;
            continue;
        }

        if trimmed == "/compact" {
            let (bm, am, bt, at) = sess.compact_history();
            writeln!(
                writer,
                "Compacted history: {bm} -> {am} message(s), ~{bt} -> ~{at} tokens."
            )?;
            writer.flush()?;
            continue;
        }

        if trimmed == "/model" || trimmed.starts_with("/model ") {
            let arg = trimmed.strip_prefix("/model").unwrap_or("").trim();
            if arg.is_empty() {
                writeln!(writer, "Active model: {} (ctx={}K)", sess.model, sess.ctx_k)?;
            } else {
                sess.model = arg.to_owned();
                writeln!(writer, "Switched active TUI model to `{}`.", sess.model)?;
            }
            writer.flush()?;
            continue;
        }

        if trimmed == "/autotune" || trimmed.starts_with("/autotune ") {
            let rest = trimmed.strip_prefix("/autotune").unwrap_or("").trim();
            let apply = rest.contains("--apply");
            let path_str = rest.replace("--apply", "").trim().to_owned();
            let cfg = load_sonic_config(&sess.workspace, sess.home_dir.as_deref());
            let target_path = if !path_str.is_empty() {
                Some(PathBuf::from(path_str))
            } else {
                cfg.engine.default_model_path.as_ref().map(PathBuf::from)
            };
            match target_path {
                Some(p) => {
                    let hw = HardwareProfile::detect();
                    match compute_autotune_plan(&p, &hw, Some(sess.ctx_k), false, false) {
                        Ok(plan) => {
                            let ctx_k = (plan.ctx_tokens / 1024).max(4);
                            writeln!(
                                writer,
                                "Auto-Tune: model={} arch={} tier={} kv={} ctx={}K mtp={} (~{:.0}/{:.0} MiB VRAM, ~{:.1} tok/s)",
                                plan.inspection.name,
                                plan.inspection.architecture,
                                plan.tier,
                                plan.kv_dtype,
                                ctx_k,
                                plan.use_mtp_tree,
                                plan.estimated_vram_mib,
                                plan.vram_breakdown.gpu_total_vram_mib,
                                plan.estimated_tok_per_sec
                            )?;
                            if apply {
                                let mut updated = cfg;
                                apply_autotune_plan_to_config(&mut updated, &plan);
                                save_sonic_config(&updated, sess.home_dir.as_deref())?;
                                sess.model = plan.inspection.name;
                                sess.ctx_k = ctx_k;
                                writeln!(
                                    writer,
                                    "Applied auto-tune plan to ~/.sonic/config.toml."
                                )?;
                            }
                        }
                        Err(err) => {
                            writeln!(writer, "Auto-tune failed: {err}")?;
                        }
                    }
                }
                None => {
                    writeln!(
                        writer,
                        "Usage: /autotune <path-to-model.gguf> [--apply] (no default model path configured)"
                    )?;
                }
            }
            writer.flush()?;
            continue;
        }

        if trimmed == "/btw" || trimmed.starts_with("/btw ") {
            let q = trimmed.strip_prefix("/btw").unwrap_or("").trim();
            if q.is_empty() {
                writeln!(writer, "Usage: /btw <quick side question>")?;
                writer.flush()?;
                continue;
            }
            let ephemeral_msgs = vec![
                ChatMessage::system(
                    "You are Sonic answering a brief /btw side question. Reply concisely in 1-3 sentences.",
                ),
                ChatMessage::user(q),
            ];
            sess.stream_completion(ephemeral_msgs, &mut writer, "btw", false)
                .await?;
            continue;
        }

        if trimmed == "/skills" || trimmed.starts_with("/skills ") {
            let filter = trimmed
                .strip_prefix("/skills")
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let mut mgr = SkillManager::with_default_roots(&sess.workspace, None);
            let _ = mgr.discover();
            let all = mgr.list();
            let shown: Vec<_> = all
                .into_iter()
                .filter(|s| {
                    filter.is_empty()
                        || s.id.to_ascii_lowercase().contains(&filter)
                        || s.metadata
                            .description
                            .to_ascii_lowercase()
                            .contains(&filter)
                })
                .collect();
            if shown.is_empty() {
                writeln!(writer, "No matching skills found.")?;
            } else {
                writeln!(writer, "Skills ({}):", shown.len())?;
                for s in shown.iter().take(20) {
                    writeln!(writer, "  {:<24} {}", s.id, s.metadata.description)?;
                }
            }
            writer.flush()?;
            continue;
        }

        if trimmed == "/memory" || trimmed.starts_with("/memory ") {
            let arg = trimmed.strip_prefix("/memory").unwrap_or("").trim();
            if arg.is_empty() || arg == "show" {
                let mem = read_memory_scope(sess.home_dir.as_deref(), MemoryScopeArg::Memory)?;
                let usr = read_memory_scope(sess.home_dir.as_deref(), MemoryScopeArg::User)?;
                writeln!(
                    writer,
                    "MEMORY.md ({} entries, {}/{} chars):",
                    mem.entries.len(),
                    mem.chars_used,
                    mem.max_chars
                )?;
                for (i, e) in mem.entries.iter().enumerate() {
                    writeln!(writer, "  {}. {e}", i + 1)?;
                }
                writeln!(
                    writer,
                    "USER.md ({} entries, {}/{} chars):",
                    usr.entries.len(),
                    usr.chars_used,
                    usr.max_chars
                )?;
                for (i, e) in usr.entries.iter().enumerate() {
                    writeln!(writer, "  {}. {e}", i + 1)?;
                }
            } else if let Some(entry) = arg.strip_prefix("add ") {
                match append_memory_entry(sess.home_dir.as_deref(), MemoryScopeArg::Memory, entry) {
                    Ok(snap) => writeln!(
                        writer,
                        "Saved to MEMORY.md ({} entries, {}/{} chars).",
                        snap.entries.len(),
                        snap.chars_used,
                        snap.max_chars
                    )?,
                    Err(err) => writeln!(writer, "Memory rejected: {err}")?,
                }
            } else if let Some(entry) = arg.strip_prefix("user ") {
                match append_memory_entry(sess.home_dir.as_deref(), MemoryScopeArg::User, entry) {
                    Ok(snap) => writeln!(
                        writer,
                        "Saved to USER.md ({} entries, {}/{} chars).",
                        snap.entries.len(),
                        snap.chars_used,
                        snap.max_chars
                    )?,
                    Err(err) => writeln!(writer, "Memory rejected: {err}")?,
                }
            } else {
                writeln!(
                    writer,
                    "Usage: /memory [show | add <fact> | user <preference>]"
                )?;
            }
            writer.flush()?;
            continue;
        }

        if trimmed == "/stats" {
            let saved = load_stats_report(&sess.workspace, sess.home_dir.as_deref());
            writeln!(
                writer,
                "Stats | saved: {} sessions, {} tok, {:.1} avg / {:.1} peak tok/s | this TUI: {} turns, {} tok, {:.1} avg / {:.1} peak tok/s",
                saved.total_sessions,
                saved.total_tokens,
                saved.avg_tok_per_sec,
                saved.peak_tok_per_sec,
                sess.turns,
                sess.tokens_generated,
                sess.avg_tok_per_sec(),
                sess.peak_tok_per_sec
            )?;
            writer.flush()?;
            continue;
        }

        if trimmed.starts_with('/') {
            writeln!(
                writer,
                "Unknown slash command `{trimmed}`. Type `/help` for available commands."
            )?;
            writer.flush()?;
            continue;
        }

        sess.history.push(ChatMessage::user(trimmed));
        let req_msgs = sess.history.clone();
        sess.stream_completion(req_msgs, &mut writer, "sonic", true)
            .await?;
    }

    Ok(())
}

/// Ensures `Path` helper stays used cleanly in external callers if needed.
#[must_use]
pub fn default_tui_options(workspace: &Path, home_dir: Option<PathBuf>) -> TuiOptions {
    TuiOptions {
        workspace: workspace.to_path_buf(),
        home_dir,
        model: None,
        ctx: None,
        enable_thinking: None,
        server_url: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn tui_streams_tokens_with_tok_per_sec_footer_and_handles_slash_commands() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let srv = tokio::spawn(async move {
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().await.expect("accept");
                let mut buf = vec![0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let sse = concat!(
                    "data: {\"id\":\"t1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gemma-4-e4b\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Fast \"},\"finish_reason\":null}]}\n\n",
                    "data: {\"id\":\"t1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gemma-4-e4b\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"CUDA!\"},\"finish_reason\":\"stop\"}]}\n\n",
                    "data: [DONE]\n\n"
                );
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                    sse.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let home =
            std::env::temp_dir().join(format!("sonic-tui-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&home).expect("mkdir");
        let opts = TuiOptions {
            workspace: home.clone(),
            home_dir: Some(home.clone()),
            model: Some("gemma-4-e4b".to_owned()),
            ctx: Some(128),
            enable_thinking: Some(false),
            server_url: Some(format!("http://{addr}")),
        };

        let script = "/help\n/model qwen3-coder\n/memory add Always use strict clippy\n/memory show\n/btw Quick check\nHello Sonic\n/compact\n/stats\n/clear\n/quit\n";
        let mut out = Vec::new();
        run_tui_with_io(opts, io::Cursor::new(script.as_bytes()), &mut out)
            .await
            .expect("tui ok");

        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("Sonic TUI"));
        assert!(text.contains("Switched active TUI model to `qwen3-coder`"));
        assert!(text.contains("Always use strict clippy"));
        assert!(text.contains("btw> Fast CUDA!"));
        assert!(text.contains("sonic> Fast CUDA!"));
        assert!(text.contains("tok/s"));
        assert!(text.contains("Compacted history:"));
        assert!(text.contains("Stats | saved:"));
        assert!(text.contains("Cleared"));

        let _ = srv.await;
        let _ = std::fs::remove_dir_all(&home);
    }
}
