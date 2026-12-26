use std::collections::HashMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sonic_protocol::{ChatMessage, ChatRole, ToolCall};
use uuid::Uuid;

use crate::error::AgentError;

/// Context token accounting buckets visualized in the Sonic Context Inspector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextBucket {
    System,
    Rules,
    Skills,
    Memory,
    Files,
    Tools,
    History,
    KvCached,
}

/// Named static/semi-static context item placed into a bucket (system, rules, skills, memory, files, tools).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BucketItem {
    pub id: String,
    pub label: String,
    pub bucket: ContextBucket,
    pub content: String,
    pub tokens: usize,
    pub pinned: bool,
}

/// Node inside the tree-structured conversation DAG supporting branches, forks, and checkpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextNode {
    pub id: String,
    pub parent_id: Option<String>,
    pub branch_name: String,
    pub role: ChatRole,
    pub content: String,
    pub tool_calls: Option<Vec<ToolCall>>,
    pub tool_call_id: Option<String>,
    pub bucket: ContextBucket,
    pub tokens: usize,
    pub pinned: bool,
    pub pruned: bool,
    pub checkpoint_label: Option<String>,
    pub created_at: DateTime<Utc>,
}

/// Exact token budget breakdown across all context buckets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenBudgetBreakdown {
    pub system: usize,
    pub rules: usize,
    pub skills: usize,
    pub memory: usize,
    pub files: usize,
    pub tools: usize,
    pub history: usize,
    pub kv_cached: usize,
    pub total_tokens: usize,
    pub max_context_tokens: usize,
    pub available_tokens: usize,
    pub utilization_pct: f32,
}

/// Named checkpoint metadata pointing at a node in the conversation DAG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointInfo {
    pub node_id: String,
    pub label: String,
    pub branch_name: String,
    pub created_at: DateTime<Utc>,
}

/// Preview generated prior to compacting older history nodes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionPreview {
    pub candidate_node_ids: Vec<String>,
    pub preserved_pinned_count: usize,
    pub preserved_recent_count: usize,
    pub tokens_before: usize,
    pub estimated_tokens_after: usize,
    pub tokens_saved: usize,
    pub draft_summary: String,
}

/// Result returned after applying context compaction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionResult {
    pub compacted_count: usize,
    pub tokens_saved: usize,
    pub summary_node_id: String,
    pub summary: String,
}

/// Visual Context Manager tracking token budgets, pinning, pruning, DAG branching, checkpoints, and compaction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextManager {
    max_context_tokens: usize,
    kv_cached_tokens: usize,
    bucket_items: HashMap<String, BucketItem>,
    nodes: HashMap<String, ContextNode>,
    branches: HashMap<String, Option<String>>,
    active_branch: String,
}

impl ContextManager {
    /// Creates a new context manager with a `main` branch and `max_context_tokens` window.
    #[must_use]
    pub fn new(max_context_tokens: usize) -> Self {
        let mut branches = HashMap::new();
        branches.insert("main".to_owned(), None);
        Self {
            max_context_tokens: max_context_tokens.max(1),
            kv_cached_tokens: 0,
            bucket_items: HashMap::new(),
            nodes: HashMap::new(),
            branches,
            active_branch: "main".to_owned(),
        }
    }

    #[must_use]
    pub fn max_context_tokens(&self) -> usize {
        self.max_context_tokens
    }

    pub fn set_max_context_tokens(&mut self, max_tokens: usize) {
        self.max_context_tokens = max_tokens.max(1);
    }

    /// Updates exact KV-cached token count reported by `sonic-server`.
    pub fn set_kv_cached_tokens(&mut self, tokens: usize) {
        self.kv_cached_tokens = tokens;
    }

    #[must_use]
    pub fn active_branch(&self) -> &str {
        &self.active_branch
    }

    #[must_use]
    pub fn active_head_id(&self) -> Option<&str> {
        self.branches
            .get(&self.active_branch)
            .and_then(|opt| opt.as_deref())
    }

    /// Inserts or replaces a bucketed prompt item (`System`, `Rules`, `Skills`, `Memory`, `Files`, `Tools`).
    pub fn set_bucket_item(
        &mut self,
        id: impl Into<String>,
        label: impl Into<String>,
        bucket: ContextBucket,
        content: impl Into<String>,
        pinned: bool,
    ) {
        let id = id.into();
        let content = content.into();
        let tokens = estimate_tokens(&content);
        self.bucket_items.insert(
            id.clone(),
            BucketItem {
                id,
                label: label.into(),
                bucket,
                content,
                tokens,
                pinned,
            },
        );
    }

    /// Removes a bucket item by ID.
    pub fn remove_bucket_item(&mut self, id: &str) -> Option<BucketItem> {
        self.bucket_items.remove(id)
    }

    #[must_use]
    pub fn bucket_items(&self) -> Vec<&BucketItem> {
        let mut items: Vec<&BucketItem> = self.bucket_items.values().collect();
        items.sort_by(|a, b| a.id.cmp(&b.id));
        items
    }

    /// Appends a new conversation node to the active branch head and returns its node ID.
    pub fn append_message(
        &mut self,
        role: ChatRole,
        content: impl Into<String>,
        tool_calls: Option<Vec<ToolCall>>,
        tool_call_id: Option<String>,
    ) -> String {
        let content = content.into();
        let extra_tc_tokens = tool_calls
            .as_ref()
            .map(|calls| {
                calls
                    .iter()
                    .map(|c| {
                        estimate_tokens(&c.function.name) + estimate_tokens(&c.function.arguments)
                    })
                    .sum::<usize>()
            })
            .unwrap_or(0);
        let tokens = estimate_tokens(&content) + extra_tc_tokens + 4;
        let id = Uuid::new_v4().to_string();
        let parent_id = self.branches.get(&self.active_branch).cloned().flatten();

        let node = ContextNode {
            id: id.clone(),
            parent_id,
            branch_name: self.active_branch.clone(),
            role,
            content,
            tool_calls,
            tool_call_id,
            bucket: ContextBucket::History,
            tokens,
            pinned: false,
            pruned: false,
            checkpoint_label: None,
            created_at: Utc::now(),
        };

        self.nodes.insert(id.clone(), node);
        self.branches
            .insert(self.active_branch.clone(), Some(id.clone()));
        id
    }

    /// Pins or unpins a history node so compaction and pruning preserve it.
    pub fn pin_node(&mut self, node_id: &str, pinned: bool) -> Result<(), AgentError> {
        let node = self
            .nodes
            .get_mut(node_id)
            .ok_or_else(|| AgentError::ContextNotFound(node_id.to_owned()))?;
        node.pinned = pinned;
        Ok(())
    }

    /// Marks or unmarks a history node as pruned (excluded from prompt assembly).
    pub fn prune_node(&mut self, node_id: &str, pruned: bool) -> Result<(), AgentError> {
        let node = self
            .nodes
            .get_mut(node_id)
            .ok_or_else(|| AgentError::ContextNotFound(node_id.to_owned()))?;
        node.pruned = pruned;
        Ok(())
    }

    /// Labels the active head node (or specified node) as a named rewind checkpoint.
    pub fn create_checkpoint(
        &mut self,
        label: impl Into<String>,
        node_id: Option<&str>,
    ) -> Result<CheckpointInfo, AgentError> {
        let target_id = match node_id {
            Some(id) => id.to_owned(),
            None => self
                .active_head_id()
                .ok_or_else(|| AgentError::ContextNotFound("empty active branch".to_owned()))?
                .to_owned(),
        };
        let label = label.into();
        let node = self
            .nodes
            .get_mut(&target_id)
            .ok_or_else(|| AgentError::ContextNotFound(target_id.clone()))?;
        node.checkpoint_label = Some(label.clone());
        Ok(CheckpointInfo {
            node_id: target_id,
            label,
            branch_name: node.branch_name.clone(),
            created_at: node.created_at,
        })
    }

    /// Lists all named checkpoints across the conversation DAG.
    #[must_use]
    pub fn list_checkpoints(&self) -> Vec<CheckpointInfo> {
        let mut list: Vec<CheckpointInfo> = self
            .nodes
            .values()
            .filter_map(|n| {
                n.checkpoint_label.as_ref().map(|label| CheckpointInfo {
                    node_id: n.id.clone(),
                    label: label.clone(),
                    branch_name: n.branch_name.clone(),
                    created_at: n.created_at,
                })
            })
            .collect();
        list.sort_by_key(|c| c.created_at);
        list
    }

    /// Rewinds the active branch head pointer back to an ancestor or checkpoint node without deleting history.
    pub fn rewind_to(&mut self, node_id: &str) -> Result<(), AgentError> {
        if !self.nodes.contains_key(node_id) {
            return Err(AgentError::ContextNotFound(node_id.to_owned()));
        }
        self.branches
            .insert(self.active_branch.clone(), Some(node_id.to_owned()));
        Ok(())
    }

    /// Forks a new named branch starting at `from_node_id` (or current active head) and switches to it.
    pub fn fork_branch(
        &mut self,
        branch_name: impl Into<String>,
        from_node_id: Option<&str>,
    ) -> Result<String, AgentError> {
        let name = branch_name.into();
        let head = match from_node_id {
            Some(id) => {
                if !self.nodes.contains_key(id) {
                    return Err(AgentError::ContextNotFound(id.to_owned()));
                }
                Some(id.to_owned())
            }
            None => self.active_head_id().map(ToOwned::to_owned),
        };
        self.branches.insert(name.clone(), head);
        self.active_branch = name.clone();
        Ok(name)
    }

    /// Switches active conversation branch.
    pub fn switch_branch(&mut self, branch_name: &str) -> Result<(), AgentError> {
        if !self.branches.contains_key(branch_name) {
            return Err(AgentError::ContextNotFound(branch_name.to_owned()));
        }
        self.active_branch = branch_name.to_owned();
        Ok(())
    }

    /// Lists all branch names.
    #[must_use]
    pub fn list_branches(&self) -> Vec<String> {
        let mut names: Vec<String> = self.branches.keys().cloned().collect();
        names.sort();
        names
    }

    /// Returns the ordered root-to-head lineage of nodes for the active branch.
    #[must_use]
    pub fn active_lineage(&self) -> Vec<&ContextNode> {
        let mut chain = Vec::new();
        let mut cursor = self.active_head_id();
        while let Some(id) = cursor {
            let Some(node) = self.nodes.get(id) else {
                break;
            };
            chain.push(node);
            cursor = node.parent_id.as_deref();
        }
        chain.reverse();
        chain
    }

    /// Computes exact token budget breakdown across all 8 context buckets.
    #[must_use]
    pub fn breakdown(&self) -> TokenBudgetBreakdown {
        let mut system = 0usize;
        let mut rules = 0usize;
        let mut skills = 0usize;
        let mut memory = 0usize;
        let mut files = 0usize;
        let mut tools = 0usize;

        for item in self.bucket_items.values() {
            match item.bucket {
                ContextBucket::System => system += item.tokens,
                ContextBucket::Rules => rules += item.tokens,
                ContextBucket::Skills => skills += item.tokens,
                ContextBucket::Memory => memory += item.tokens,
                ContextBucket::Files => files += item.tokens,
                ContextBucket::Tools => tools += item.tokens,
                ContextBucket::History | ContextBucket::KvCached => {}
            }
        }

        let history: usize = self
            .active_lineage()
            .into_iter()
            .filter(|n| !n.pruned)
            .map(|n| n.tokens)
            .sum();

        let total_tokens = system + rules + skills + memory + files + tools + history;
        let kv_cached = self.kv_cached_tokens.min(total_tokens);
        let available_tokens = self.max_context_tokens.saturating_sub(total_tokens);
        let utilization_pct =
            ((total_tokens as f32) / (self.max_context_tokens as f32) * 100.0).min(100.0);

        TokenBudgetBreakdown {
            system,
            rules,
            skills,
            memory,
            files,
            tools,
            history,
            kv_cached,
            total_tokens,
            max_context_tokens: self.max_context_tokens,
            available_tokens,
            utilization_pct,
        }
    }

    /// Prunes oldest unpinned history nodes until total tokens fit within `target_tokens`.
    pub fn prune_unpinned_to_budget(&mut self, target_tokens: usize) -> Vec<String> {
        let mut pruned_ids = Vec::new();
        let candidates: Vec<String> = self
            .active_lineage()
            .into_iter()
            .filter(|n| !n.pinned && !n.pruned)
            .map(|n| n.id.clone())
            .collect();

        for id in candidates {
            if self.breakdown().total_tokens <= target_tokens {
                break;
            }
            if let Some(node) = self.nodes.get_mut(&id) {
                node.pruned = true;
                pruned_ids.push(id);
            }
        }
        pruned_ids
    }

    /// Previews compaction of older unpinned messages while keeping `keep_recent` tail messages.
    #[must_use]
    pub fn preview_compaction(&self, keep_recent: usize) -> CompactionPreview {
        let active: Vec<&ContextNode> = self
            .active_lineage()
            .into_iter()
            .filter(|n| !n.pruned)
            .collect();

        let cutoff = active.len().saturating_sub(keep_recent);
        let mut candidate_node_ids = Vec::new();
        let mut preserved_pinned_count = 0usize;
        let mut tokens_before = 0usize;
        let mut summary_lines = Vec::new();

        for node in &active[..cutoff] {
            if node.pinned {
                preserved_pinned_count += 1;
                continue;
            }
            candidate_node_ids.push(node.id.clone());
            tokens_before += node.tokens;
            let snippet: String = node.content.chars().take(120).collect();
            summary_lines.push(format!(
                "- [{:?}] {}",
                node.role,
                snippet.replace('\n', " ")
            ));
        }

        let draft_summary = if summary_lines.is_empty() {
            String::new()
        } else {
            format!(
                "Compacted conversation summary ({} messages):\n{}",
                summary_lines.len(),
                summary_lines.join("\n")
            )
        };
        let estimated_tokens_after = estimate_tokens(&draft_summary);
        let tokens_saved = tokens_before.saturating_sub(estimated_tokens_after);

        CompactionPreview {
            candidate_node_ids,
            preserved_pinned_count,
            preserved_recent_count: active.len().saturating_sub(cutoff),
            tokens_before,
            estimated_tokens_after,
            tokens_saved,
            draft_summary,
        }
    }

    /// Applies compaction, marking compacted history nodes pruned and inserting a pinned summary item.
    pub fn apply_compaction(
        &mut self,
        custom_summary: Option<String>,
        keep_recent: usize,
    ) -> CompactionResult {
        let preview = self.preview_compaction(keep_recent);
        if preview.candidate_node_ids.is_empty() {
            return CompactionResult {
                compacted_count: 0,
                tokens_saved: 0,
                summary_node_id: String::new(),
                summary: String::new(),
            };
        }

        let summary = custom_summary.unwrap_or(preview.draft_summary);
        for id in &preview.candidate_node_ids {
            if let Some(node) = self.nodes.get_mut(id) {
                node.pruned = true;
            }
        }

        let summary_id = format!("compaction-{}", Uuid::new_v4().simple());
        let summary_tokens = estimate_tokens(&summary);
        self.set_bucket_item(
            &summary_id,
            "Compacted History Summary",
            ContextBucket::Memory,
            &summary,
            true,
        );

        CompactionResult {
            compacted_count: preview.candidate_node_ids.len(),
            tokens_saved: preview.tokens_before.saturating_sub(summary_tokens),
            summary_node_id: summary_id,
            summary,
        }
    }

    /// Automatically triggers compaction when utilization exceeds `threshold_pct` (e.g. `80.0`).
    pub fn auto_compact_if_needed(
        &mut self,
        threshold_pct: f32,
        keep_recent: usize,
    ) -> Option<CompactionResult> {
        if self.breakdown().utilization_pct >= threshold_pct {
            let result = self.apply_compaction(None, keep_recent);
            if result.compacted_count > 0 {
                return Some(result);
            }
        }
        None
    }

    /// Builds OpenAI-compatible `ChatMessage` sequence from active buckets + unpruned lineage.
    #[must_use]
    pub fn build_chat_messages(&self) -> Vec<ChatMessage> {
        let mut messages = Vec::new();
        let mut system_sections = Vec::new();

        for bucket in [
            ContextBucket::System,
            ContextBucket::Rules,
            ContextBucket::Skills,
            ContextBucket::Memory,
            ContextBucket::Files,
        ] {
            let mut items: Vec<&BucketItem> = self
                .bucket_items
                .values()
                .filter(|item| item.bucket == bucket)
                .collect();
            items.sort_by(|a, b| a.id.cmp(&b.id));
            for item in items {
                system_sections.push(format!("### {}\n{}", item.label, item.content));
            }
        }

        if !system_sections.is_empty() {
            messages.push(ChatMessage::system(system_sections.join("\n\n")));
        }

        for node in self.active_lineage() {
            if node.pruned {
                continue;
            }
            messages.push(ChatMessage {
                role: node.role,
                content: if node.content.is_empty() && node.tool_calls.is_some() {
                    None
                } else {
                    Some(node.content.clone().into())
                },
                name: None,
                tool_calls: node.tool_calls.clone(),
                tool_call_id: node.tool_call_id.clone(),
            });
        }

        messages
    }
}

/// Fast deterministic token count estimator (~3.7 chars/token + punctuation heuristic).
#[must_use]
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let char_est = text.chars().count().div_ceil(4);
    let word_est = text.split_whitespace().count();
    char_est.max(word_est)
}
