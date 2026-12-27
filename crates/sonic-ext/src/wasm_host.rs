//! Layer 3 — Capability-gated `wasmtime` WASM plugin runtime with fuel metering,
//! linear memory bounds, and Sonic's JSON-over-linear-memory plugin ABI.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::future::Future;
use std::path::{Component, Path, PathBuf};
use std::task::{Context, Poll, Waker};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use wasmtime::{
    Caller, Config, Engine, Instance, Linker, Memory, Module, Store, StoreLimits,
    StoreLimitsBuilder, TypedFunc,
};

use crate::dsl::{ExtTelemetry, UiNodeSpec};
use crate::error::{ExtError, ExtResult};

/// Host error code returned when the plugin lacks the required `PluginCapability`.
pub const WASM_ERR_CAPABILITY_DENIED: i32 = -1;
/// Host error code returned when the guest buffer capacity is smaller than the payload.
pub const WASM_ERR_BUFFER_TOO_SMALL: i32 = -2;
/// Host error code returned when an input pointer/range or UTF-8 string is invalid.
pub const WASM_ERR_INVALID_ARGS: i32 = -3;
/// Host error code returned when a KV key or workspace file does not exist.
pub const WASM_ERR_NOT_FOUND: i32 = -4;

/// Fine-grained capability grants enforced per WASM plugin instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginCapability {
    UiRender,
    ReadTelemetry,
    RegisterTool,
    ReadWorkspace,
    Storage,
}

impl PluginCapability {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UiRender => "ui_render",
            Self::ReadTelemetry => "read_telemetry",
            Self::RegisterTool => "register_tool",
            Self::ReadWorkspace => "read_workspace",
            Self::Storage => "storage",
        }
    }

    pub fn from_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ui_render" | "uirender" => Some(Self::UiRender),
            "read_telemetry" | "readtelemetry" => Some(Self::ReadTelemetry),
            "register_tool" | "registertool" => Some(Self::RegisterTool),
            "read_workspace" | "readworkspace" => Some(Self::ReadWorkspace),
            "storage" => Some(Self::Storage),
            _ => None,
        }
    }
}

/// Execution and memory quotas applied to every WASM plugin store and call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WasmLimits {
    pub fuel_per_call: u64,
    pub max_memory_bytes: usize,
    pub max_kv_entries: usize,
    pub max_kv_value_bytes: usize,
    pub max_log_entries: usize,
}

impl Default for WasmLimits {
    fn default() -> Self {
        Self {
            fuel_per_call: 1_000_000,
            max_memory_bytes: 16 * 1024 * 1024, // 16 MiB linear memory ceiling
            max_kv_entries: 256,
            max_kv_value_bytes: 64 * 1024,
            max_log_entries: 128,
        }
    }
}

/// Structured log entry emitted by a WASM plugin via `sonic::host_log`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmLogEntry {
    pub level: i32,
    pub message: String,
}

/// Self-reported metadata returned from a WASM plugin's `plugin_manifest()` export.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct WasmAbiManifest {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub panel_title: Option<String>,
    #[serde(default)]
    pub tools: Vec<String>,
}

/// Pack `(ptr, len)` into a single 64-bit ABI return value (`(ptr << 32) | len`).
pub const fn pack_ptr_len(ptr: u32, len: u32) -> i64 {
    (((ptr as u64) << 32) | (len as u64)) as i64
}

/// Unpack a 64-bit ABI return value into `(ptr, len)`.
pub const fn unpack_ptr_len(packed: i64) -> (u32, u32) {
    let raw = packed as u64;
    ((raw >> 32) as u32, (raw & 0xFFFF_FFFF) as u32)
}

struct WasmStoreState {
    plugin_id: String,
    capabilities: BTreeSet<PluginCapability>,
    limits: StoreLimits,
    max_kv_entries: usize,
    max_kv_value_bytes: usize,
    max_log_entries: usize,
    telemetry_bytes: Vec<u8>,
    kv_store: BTreeMap<String, Vec<u8>>,
    logs: VecDeque<WasmLogEntry>,
    workspace_root: Option<PathBuf>,
    last_denied_capability: Option<PluginCapability>,
}

impl WasmStoreState {
    fn check_capability(&mut self, cap: PluginCapability) -> bool {
        if self.capabilities.contains(&cap) {
            true
        } else {
            self.last_denied_capability = Some(cap);
            false
        }
    }
}

/// Capability-gated `wasmtime` host engine shared across loaded WASM plugins.
pub struct WasmHost {
    engine: Engine,
    limits: WasmLimits,
}

impl WasmHost {
    pub fn new(limits: WasmLimits) -> ExtResult<Self> {
        let mut config = Config::new();
        config.consume_fuel(true);
        config.async_support(true);
        let engine = Engine::new(&config).map_err(|err| ExtError::WasmError {
            plugin_id: "<engine>".into(),
            message: err.to_string(),
        })?;
        Ok(Self { engine, limits })
    }

    pub fn limits(&self) -> WasmLimits {
        self.limits
    }

    /// Compile and instantiate a WASM plugin binary with explicit capability grants.
    pub fn load_plugin(
        &self,
        plugin_id: impl Into<String>,
        wasm_bytes: &[u8],
        capabilities: BTreeSet<PluginCapability>,
        workspace_root: Option<PathBuf>,
    ) -> ExtResult<WasmPluginInstance> {
        let id = plugin_id.into();
        let module = Module::new(&self.engine, wasm_bytes).map_err(|err| ExtError::WasmError {
            plugin_id: id.clone(),
            message: format!("failed to compile WASM module: {err}"),
        })?;

        let mut linker: Linker<WasmStoreState> = Linker::new(&self.engine);
        register_host_imports(&mut linker, &id)?;

        let store_limits = StoreLimitsBuilder::new()
            .memory_size(self.limits.max_memory_bytes)
            .table_elements(4_096)
            .instances(4)
            .memories(2)
            .tables(4)
            .build();

        let state = WasmStoreState {
            plugin_id: id.clone(),
            capabilities: capabilities.clone(),
            limits: store_limits,
            max_kv_entries: self.limits.max_kv_entries,
            max_kv_value_bytes: self.limits.max_kv_value_bytes,
            max_log_entries: self.limits.max_log_entries,
            telemetry_bytes: serde_json::to_vec(&ExtTelemetry::default().to_json_value())?,
            kv_store: BTreeMap::new(),
            logs: VecDeque::new(),
            workspace_root,
            last_denied_capability: None,
        };

        let mut boxed_store = Box::new(Store::new(&self.engine, state));
        boxed_store.limiter(|s| &mut s.limits);
        configure_store_fuel(&mut boxed_store, self.limits.fuel_per_call, &id)?;

        let inst_poll =
            poll_single_fuel_quantum(linker.instantiate_async(&mut *boxed_store, &module));
        let Some(inst_res) = inst_poll else {
            std::mem::forget(boxed_store);
            return Err(ExtError::WasmError {
                plugin_id: id,
                message: format!(
                    "WASM module start exceeded fuel limit ({} fuel)",
                    self.limits.fuel_per_call
                ),
            });
        };
        let instance = inst_res.map_err(|err| map_trap_error(&id, &mut boxed_store, err))?;

        // Verify mandatory Sonic WASM ABI exports eagerly at load time.
        let memory = instance
            .get_memory(&mut *boxed_store, "memory")
            .ok_or_else(|| ExtError::WasmError {
                plugin_id: id.clone(),
                message: "missing required export `memory`".into(),
            })?;
        let alloc_fn = instance
            .get_typed_func::<i32, i32>(&mut *boxed_store, "alloc")
            .map_err(|err| ExtError::WasmError {
                plugin_id: id.clone(),
                message: format!("missing or invalid export `alloc(i32) -> i32`: {err}"),
            })?;
        let manifest_fn = instance
            .get_typed_func::<(), i64>(&mut *boxed_store, "plugin_manifest")
            .map_err(|err| ExtError::WasmError {
                plugin_id: id.clone(),
                message: format!("missing or invalid export `plugin_manifest() -> i64`: {err}"),
            })?;
        let render_fn = instance
            .get_typed_func::<(), i64>(&mut *boxed_store, "render_panel")
            .map_err(|err| ExtError::WasmError {
                plugin_id: id.clone(),
                message: format!("missing or invalid export `render_panel() -> i64`: {err}"),
            })?;
        let invoke_fn = instance
            .get_typed_func::<(i32, i32), i64>(&mut *boxed_store, "invoke_tool")
            .map_err(|err| ExtError::WasmError {
                plugin_id: id.clone(),
                message: format!("missing or invalid export `invoke_tool(i32, i32) -> i64`: {err}"),
            })?;

        let runtime = Box::new(WasmLiveRuntime {
            store: *boxed_store,
            _instance: instance,
            memory,
            alloc_fn,
            manifest_fn,
            render_fn,
            invoke_fn,
        });

        let mut plugin = WasmPluginInstance {
            plugin_id: id,
            fuel_per_call: self.limits.fuel_per_call,
            capabilities,
            runtime: Some(runtime),
            abi_manifest: WasmAbiManifest::default(),
        };

        plugin.abi_manifest = plugin.query_manifest()?;
        Ok(plugin)
    }
}

struct WasmLiveRuntime {
    store: Store<WasmStoreState>,
    _instance: Instance,
    memory: Memory,
    alloc_fn: TypedFunc<i32, i32>,
    manifest_fn: TypedFunc<(), i64>,
    render_fn: TypedFunc<(), i64>,
    invoke_fn: TypedFunc<(i32, i32), i64>,
}

/// Live instantiated WASM plugin owning its isolated linear memory, KV store, and capability set.
pub struct WasmPluginInstance {
    pub plugin_id: String,
    fuel_per_call: u64,
    capabilities: BTreeSet<PluginCapability>,
    runtime: Option<Box<WasmLiveRuntime>>,
    abi_manifest: WasmAbiManifest,
}

impl WasmPluginInstance {
    pub fn abi_manifest(&self) -> &WasmAbiManifest {
        &self.abi_manifest
    }

    pub fn capabilities(&self) -> &BTreeSet<PluginCapability> {
        &self.capabilities
    }

    pub fn logs(&self) -> Vec<WasmLogEntry> {
        self.runtime
            .as_ref()
            .map(|rt| rt.store.data().logs.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub fn kv_snapshot(&self) -> BTreeMap<String, Vec<u8>> {
        self.runtime
            .as_ref()
            .map(|rt| rt.store.data().kv_store.clone())
            .unwrap_or_default()
    }

    pub fn update_telemetry(&mut self, telemetry: &ExtTelemetry) -> ExtResult<()> {
        if let Some(rt) = self.runtime.as_mut() {
            rt.store.data_mut().telemetry_bytes = serde_json::to_vec(&telemetry.to_json_value())?;
        }
        Ok(())
    }

    /// Query `plugin_manifest()` from the WASM module.
    pub fn query_manifest(&mut self) -> ExtResult<WasmAbiManifest> {
        let packed = self.call_zero_arg_i64(ExportTarget::Manifest)?;
        let bytes = self.read_guest_slice(packed)?;
        serde_json::from_slice(&bytes).map_err(|err| ExtError::WasmError {
            plugin_id: self.plugin_id.clone(),
            message: format!("invalid JSON from plugin_manifest(): {err}"),
        })
    }

    /// Invoke `render_panel()` (requires `PluginCapability::UiRender`) and parse the returned JSON `UiNodeSpec`.
    pub fn render_panel(&mut self, telemetry: &ExtTelemetry) -> ExtResult<UiNodeSpec> {
        if !self.capabilities.contains(&PluginCapability::UiRender) {
            return Err(ExtError::CapabilityDenied {
                plugin_id: self.plugin_id.clone(),
                capability: PluginCapability::UiRender.as_str().into(),
            });
        }
        self.update_telemetry(telemetry)?;
        let packed = self.call_zero_arg_i64(ExportTarget::RenderPanel)?;
        let bytes = self.read_guest_slice(packed)?;
        let spec: UiNodeSpec =
            serde_json::from_slice(&bytes).map_err(|err| ExtError::WasmError {
                plugin_id: self.plugin_id.clone(),
                message: format!("render_panel() returned invalid UiNodeSpec JSON: {err}"),
            })?;
        spec.validate()?;
        Ok(spec)
    }

    /// Invoke `invoke_tool(ptr, len)` (requires `PluginCapability::RegisterTool`).
    pub fn invoke_tool(&mut self, tool_name: &str, arguments: &Value) -> ExtResult<Value> {
        if !self.capabilities.contains(&PluginCapability::RegisterTool) {
            return Err(ExtError::CapabilityDenied {
                plugin_id: self.plugin_id.clone(),
                capability: PluginCapability::RegisterTool.as_str().into(),
            });
        }
        let payload = serde_json::to_vec(&json!({
            "tool": tool_name,
            "arguments": arguments,
        }))?;
        self.call_invoke_raw(&payload)
    }

    /// Dispatch a UI button/toggle/input action to `invoke_tool` (requires `UiRender` or `RegisterTool`).
    pub fn dispatch_panel_action(
        &mut self,
        action_id: &str,
        payload: Option<&Value>,
    ) -> ExtResult<Value> {
        if !self.capabilities.contains(&PluginCapability::UiRender)
            && !self.capabilities.contains(&PluginCapability::RegisterTool)
        {
            return Err(ExtError::CapabilityDenied {
                plugin_id: self.plugin_id.clone(),
                capability: PluginCapability::UiRender.as_str().into(),
            });
        }
        let body = serde_json::to_vec(&json!({
            "tool": action_id,
            "action_id": action_id,
            "arguments": payload.cloned().unwrap_or(Value::Null),
        }))?;
        self.call_invoke_raw(&body)
    }

    fn call_zero_arg_i64(&mut self, target: ExportTarget) -> ExtResult<i64> {
        let fuel_budget = self.fuel_per_call;
        let plugin_id = self.plugin_id.clone();

        let outcome = {
            let rt = self.runtime.as_mut().ok_or_else(|| ExtError::WasmError {
                plugin_id: plugin_id.clone(),
                message: "WASM plugin instance terminated after exceeding fuel limit".into(),
            })?;
            configure_store_fuel(&mut rt.store, fuel_budget, &plugin_id)?;
            let func = match target {
                ExportTarget::Manifest => rt.manifest_fn.clone(),
                ExportTarget::RenderPanel => rt.render_fn.clone(),
            };
            poll_single_fuel_quantum(func.call_async(&mut rt.store, ()))
        };

        let Some(call_res) = outcome else {
            std::mem::forget(self.runtime.take());
            return Err(ExtError::WasmError {
                plugin_id,
                message: format!("WASM execution exceeded fuel limit ({fuel_budget} fuel)"),
            });
        };

        let rt = self.runtime.as_mut().ok_or_else(|| ExtError::WasmError {
            plugin_id: plugin_id.clone(),
            message: "WASM runtime unavailable".into(),
        })?;
        let packed = call_res.map_err(|err| map_trap_error(&plugin_id, &mut rt.store, err))?;
        check_denied_capability(&plugin_id, &mut rt.store)?;
        Ok(packed)
    }

    fn call_invoke_raw(&mut self, req_bytes: &[u8]) -> ExtResult<Value> {
        let fuel_budget = self.fuel_per_call;
        let plugin_id = self.plugin_id.clone();
        let req_len = i32::try_from(req_bytes.len()).map_err(|_| ExtError::WasmError {
            plugin_id: plugin_id.clone(),
            message: "tool request payload exceeds i32::MAX".into(),
        })?;

        // Step 1: allocate guest buffer via `alloc(req_len)` under fuel guard
        let alloc_outcome = {
            let rt = self.runtime.as_mut().ok_or_else(|| ExtError::WasmError {
                plugin_id: plugin_id.clone(),
                message: "WASM plugin instance terminated after exceeding fuel limit".into(),
            })?;
            configure_store_fuel(&mut rt.store, fuel_budget, &plugin_id)?;
            let alloc_fn = rt.alloc_fn.clone();
            poll_single_fuel_quantum(alloc_fn.call_async(&mut rt.store, req_len))
        };

        let Some(alloc_res) = alloc_outcome else {
            std::mem::forget(self.runtime.take());
            return Err(ExtError::WasmError {
                plugin_id,
                message: format!("WASM alloc() exceeded fuel limit ({fuel_budget} fuel)"),
            });
        };

        let guest_ptr = {
            let rt = self.runtime.as_mut().ok_or_else(|| ExtError::WasmError {
                plugin_id: plugin_id.clone(),
                message: "WASM runtime unavailable".into(),
            })?;
            let ptr = alloc_res.map_err(|err| map_trap_error(&plugin_id, &mut rt.store, err))?;
            check_denied_capability(&plugin_id, &mut rt.store)?;
            let ptr_usize = usize::try_from(ptr).map_err(|_| ExtError::WasmError {
                plugin_id: plugin_id.clone(),
                message: format!("alloc({req_len}) returned negative pointer {ptr}"),
            })?;
            rt.memory
                .write(&mut rt.store, ptr_usize, req_bytes)
                .map_err(|err| ExtError::WasmError {
                    plugin_id: plugin_id.clone(),
                    message: format!("failed writing request into guest memory: {err}"),
                })?;
            ptr
        };

        // Step 2: call `invoke_tool(guest_ptr, req_len)` under fuel guard
        let invoke_outcome = {
            let rt = self.runtime.as_mut().ok_or_else(|| ExtError::WasmError {
                plugin_id: plugin_id.clone(),
                message: "WASM runtime unavailable".into(),
            })?;
            configure_store_fuel(&mut rt.store, fuel_budget, &plugin_id)?;
            let invoke_fn = rt.invoke_fn.clone();
            poll_single_fuel_quantum(invoke_fn.call_async(&mut rt.store, (guest_ptr, req_len)))
        };

        let Some(invoke_res) = invoke_outcome else {
            std::mem::forget(self.runtime.take());
            return Err(ExtError::WasmError {
                plugin_id,
                message: format!("WASM invoke_tool() exceeded fuel limit ({fuel_budget} fuel)"),
            });
        };

        let packed = {
            let rt = self.runtime.as_mut().ok_or_else(|| ExtError::WasmError {
                plugin_id: plugin_id.clone(),
                message: "WASM runtime unavailable".into(),
            })?;
            let val = invoke_res.map_err(|err| map_trap_error(&plugin_id, &mut rt.store, err))?;
            check_denied_capability(&plugin_id, &mut rt.store)?;
            val
        };

        let resp_bytes = self.read_guest_slice(packed)?;
        serde_json::from_slice(&resp_bytes).map_err(|err| ExtError::WasmError {
            plugin_id,
            message: format!("invoke_tool() returned invalid JSON: {err}"),
        })
    }

    fn read_guest_slice(&self, packed: i64) -> ExtResult<Vec<u8>> {
        let rt = self.runtime.as_ref().ok_or_else(|| ExtError::WasmError {
            plugin_id: self.plugin_id.clone(),
            message: "WASM runtime unavailable".into(),
        })?;
        let (ptr, len) = unpack_ptr_len(packed);
        let start = ptr as usize;
        let end = start
            .checked_add(len as usize)
            .ok_or_else(|| ExtError::WasmError {
                plugin_id: self.plugin_id.clone(),
                message: "guest slice pointer + length overflow".into(),
            })?;
        let data = rt.memory.data(&rt.store);
        if end > data.len() {
            return Err(ExtError::WasmError {
                plugin_id: self.plugin_id.clone(),
                message: format!(
                    "guest slice [{start}..{end}] exceeds linear memory size {}",
                    data.len()
                ),
            });
        }
        Ok(data[start..end].to_vec())
    }
}

#[derive(Clone, Copy)]
enum ExportTarget {
    Manifest,
    RenderPanel,
}

fn configure_store_fuel(
    store: &mut Store<WasmStoreState>,
    fuel_per_call: u64,
    plugin_id: &str,
) -> ExtResult<()> {
    store.data_mut().last_denied_capability = None;
    let map_err = |err: wasmtime::Error| ExtError::WasmError {
        plugin_id: plugin_id.to_string(),
        message: err.to_string(),
    };
    // Allocate >= 2 quanta in the store and trigger a fiber yield right at `fuel_per_call`
    // so runaway loops suspend cleanly on the fiber boundary instead of longjmp-unwinding.
    let reserve = fuel_per_call.saturating_mul(4).max(4);
    store.set_fuel(reserve).map_err(map_err)?;
    store
        .fuel_async_yield_interval(Some(fuel_per_call.max(1)))
        .map_err(map_err)?;
    Ok(())
}

/// Poll a `wasmtime` fiber future for exactly one fuel quantum (`fuel_per_call`).
/// Returns `Some(output)` if the guest completed within its fuel budget, or `None`
/// if it hit the fuel yield boundary (quarantining the suspended fiber safely).
fn poll_single_fuel_quantum<F>(fut: F) -> Option<F::Output>
where
    F: Future,
{
    let mut pinned = Box::pin(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    match pinned.as_mut().poll(&mut cx) {
        Poll::Ready(output) => Some(output),
        Poll::Pending => {
            std::mem::forget(pinned);
            None
        }
    }
}

fn check_denied_capability(plugin_id: &str, store: &mut Store<WasmStoreState>) -> ExtResult<()> {
    if let Some(denied) = store.data_mut().last_denied_capability.take() {
        return Err(ExtError::CapabilityDenied {
            plugin_id: plugin_id.to_string(),
            capability: denied.as_str().to_string(),
        });
    }
    Ok(())
}

fn map_trap_error(
    plugin_id: &str,
    store: &mut Store<WasmStoreState>,
    err: wasmtime::Error,
) -> ExtError {
    if let Some(denied) = store.data_mut().last_denied_capability.take() {
        return ExtError::CapabilityDenied {
            plugin_id: plugin_id.to_string(),
            capability: denied.as_str().to_string(),
        };
    }
    ExtError::WasmError {
        plugin_id: plugin_id.to_string(),
        message: err.to_string(),
    }
}

fn register_host_imports(linker: &mut Linker<WasmStoreState>, plugin_id: &str) -> ExtResult<()> {
    let map_link_err = |err: wasmtime::Error| ExtError::WasmError {
        plugin_id: plugin_id.to_string(),
        message: err.to_string(),
    };

    // sonic::host_log(level: i32, ptr: i32, len: i32)
    linker
        .func_wrap(
            "sonic",
            "host_log",
            |mut caller: Caller<'_, WasmStoreState>, level: i32, ptr: i32, len: i32| {
                let Some(bytes) = read_caller_bytes(&mut caller, ptr, len, 4_096) else {
                    return;
                };
                let msg = String::from_utf8_lossy(&bytes).into_owned();
                tracing::debug!(
                    plugin = %caller.data().plugin_id,
                    level,
                    "{msg}"
                );
                let max_logs = caller.data().max_log_entries;
                let logs = &mut caller.data_mut().logs;
                if logs.len() >= max_logs {
                    logs.pop_front();
                }
                logs.push_back(WasmLogEntry {
                    level,
                    message: msg,
                });
            },
        )
        .map_err(map_link_err)?;

    // sonic::host_get_telemetry(out_ptr: i32, out_cap: i32) -> i32
    linker
        .func_wrap(
            "sonic",
            "host_get_telemetry",
            |mut caller: Caller<'_, WasmStoreState>, out_ptr: i32, out_cap: i32| -> i32 {
                if !caller
                    .data_mut()
                    .check_capability(PluginCapability::ReadTelemetry)
                {
                    return WASM_ERR_CAPABILITY_DENIED;
                }
                let payload = caller.data().telemetry_bytes.clone();
                write_caller_bytes(&mut caller, out_ptr, out_cap, &payload)
            },
        )
        .map_err(map_link_err)?;

    // sonic::host_kv_get(key_ptr: i32, key_len: i32, out_ptr: i32, out_cap: i32) -> i32
    linker
        .func_wrap(
            "sonic",
            "host_kv_get",
            |mut caller: Caller<'_, WasmStoreState>,
             key_ptr: i32,
             key_len: i32,
             out_ptr: i32,
             out_cap: i32|
             -> i32 {
                if !caller
                    .data_mut()
                    .check_capability(PluginCapability::Storage)
                {
                    return WASM_ERR_CAPABILITY_DENIED;
                }
                let Some(key_bytes) = read_caller_bytes(&mut caller, key_ptr, key_len, 256) else {
                    return WASM_ERR_INVALID_ARGS;
                };
                let Ok(key) = String::from_utf8(key_bytes) else {
                    return WASM_ERR_INVALID_ARGS;
                };
                let Some(value) = caller.data().kv_store.get(&key).cloned() else {
                    return WASM_ERR_NOT_FOUND;
                };
                write_caller_bytes(&mut caller, out_ptr, out_cap, &value)
            },
        )
        .map_err(map_link_err)?;

    // sonic::host_kv_set(key_ptr: i32, key_len: i32, val_ptr: i32, val_len: i32) -> i32
    linker
        .func_wrap(
            "sonic",
            "host_kv_set",
            |mut caller: Caller<'_, WasmStoreState>,
             key_ptr: i32,
             key_len: i32,
             val_ptr: i32,
             val_len: i32|
             -> i32 {
                if !caller
                    .data_mut()
                    .check_capability(PluginCapability::Storage)
                {
                    return WASM_ERR_CAPABILITY_DENIED;
                }
                let max_val = caller.data().max_kv_value_bytes;
                let max_entries = caller.data().max_kv_entries;
                let Some(key_bytes) = read_caller_bytes(&mut caller, key_ptr, key_len, 256) else {
                    return WASM_ERR_INVALID_ARGS;
                };
                let Ok(key) = String::from_utf8(key_bytes) else {
                    return WASM_ERR_INVALID_ARGS;
                };
                let Some(val_bytes) = read_caller_bytes(&mut caller, val_ptr, val_len, max_val)
                else {
                    return WASM_ERR_BUFFER_TOO_SMALL;
                };
                let kv = &mut caller.data_mut().kv_store;
                if !kv.contains_key(&key) && kv.len() >= max_entries {
                    return WASM_ERR_BUFFER_TOO_SMALL;
                }
                kv.insert(key, val_bytes);
                0
            },
        )
        .map_err(map_link_err)?;

    // sonic::host_read_workspace(path_ptr: i32, path_len: i32, out_ptr: i32, out_cap: i32) -> i32
    linker
        .func_wrap(
            "sonic",
            "host_read_workspace",
            |mut caller: Caller<'_, WasmStoreState>,
             path_ptr: i32,
             path_len: i32,
             out_ptr: i32,
             out_cap: i32|
             -> i32 {
                if !caller
                    .data_mut()
                    .check_capability(PluginCapability::ReadWorkspace)
                {
                    return WASM_ERR_CAPABILITY_DENIED;
                }
                let Some(root) = caller.data().workspace_root.clone() else {
                    return WASM_ERR_NOT_FOUND;
                };
                let Some(path_bytes) = read_caller_bytes(&mut caller, path_ptr, path_len, 1_024)
                else {
                    return WASM_ERR_INVALID_ARGS;
                };
                let Ok(rel_str) = String::from_utf8(path_bytes) else {
                    return WASM_ERR_INVALID_ARGS;
                };
                let rel_path = Path::new(&rel_str);
                if rel_path.is_absolute()
                    || rel_path.components().any(|c| {
                        matches!(
                            c,
                            Component::ParentDir | Component::RootDir | Component::Prefix(_)
                        )
                    })
                {
                    return WASM_ERR_INVALID_ARGS;
                }
                let Ok(canon_root) = root.canonicalize() else {
                    return WASM_ERR_NOT_FOUND;
                };
                let candidate = canon_root.join(rel_path);
                let Ok(canon_target) = candidate.canonicalize() else {
                    return WASM_ERR_NOT_FOUND;
                };
                if !canon_target.starts_with(&canon_root) {
                    return WASM_ERR_INVALID_ARGS;
                }
                let Ok(contents) = fs::read(&canon_target) else {
                    return WASM_ERR_NOT_FOUND;
                };
                write_caller_bytes(&mut caller, out_ptr, out_cap, &contents)
            },
        )
        .map_err(map_link_err)?;

    Ok(())
}

fn read_caller_bytes(
    caller: &mut Caller<'_, WasmStoreState>,
    ptr: i32,
    len: i32,
    max_len: usize,
) -> Option<Vec<u8>> {
    let start = usize::try_from(ptr).ok()?;
    let byte_len = usize::try_from(len).ok()?;
    if byte_len > max_len {
        return None;
    }
    let end = start.checked_add(byte_len)?;
    let mem = caller.get_export("memory")?.into_memory()?;
    let data = mem.data(&*caller);
    if end > data.len() {
        return None;
    }
    Some(data[start..end].to_vec())
}

fn write_caller_bytes(
    caller: &mut Caller<'_, WasmStoreState>,
    out_ptr: i32,
    out_cap: i32,
    payload: &[u8],
) -> i32 {
    let Ok(start) = usize::try_from(out_ptr) else {
        return WASM_ERR_INVALID_ARGS;
    };
    let Ok(cap) = usize::try_from(out_cap) else {
        return WASM_ERR_INVALID_ARGS;
    };
    if payload.len() > cap {
        return WASM_ERR_BUFFER_TOO_SMALL;
    }
    let Some(end) = start.checked_add(payload.len()) else {
        return WASM_ERR_INVALID_ARGS;
    };
    let Some(mem) = caller.get_export("memory").and_then(|e| e.into_memory()) else {
        return WASM_ERR_INVALID_ARGS;
    };
    if end > mem.data(&*caller).len() {
        return WASM_ERR_INVALID_ARGS;
    }
    if mem.write(caller, start, payload).is_err() {
        return WASM_ERR_INVALID_ARGS;
    }
    i32::try_from(payload.len()).unwrap_or(WASM_ERR_BUFFER_TOO_SMALL)
}
