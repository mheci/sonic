//! Layer 2 — Embedded sandboxed Rhai scripting engine with ergonomic UI DSL builders,
//! persistent per-plugin state, live telemetry/theme bindings, and lifecycle hooks.

use std::collections::BTreeMap;

use rhai::{AST, Array, CallFnOptions, Dynamic, Engine, ImmutableString, Map, Scope};
use serde_json::Value;

use crate::dsl::{ExtTelemetry, UiNodeSpec};
use crate::error::{ExtError, ExtResult};
use crate::theme::ThemeSheet;

/// Resource limits preventing untrusted or runaway Rhai scripts from hanging or OOMing the GUI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RhaiLimits {
    pub max_operations: u64,
    pub max_call_levels: usize,
    pub max_expr_depth: usize,
    pub max_function_expr_depth: usize,
    pub max_string_size: usize,
    pub max_array_size: usize,
    pub max_map_size: usize,
}

impl Default for RhaiLimits {
    fn default() -> Self {
        Self {
            max_operations: 50_000,
            max_call_levels: 32,
            max_expr_depth: 64,
            max_function_expr_depth: 32,
            max_string_size: 65_536,
            max_array_size: 4_096,
            max_map_size: 1_024,
        }
    }
}

/// Shared sandboxed `rhai::Engine` pre-populated with Sonic's Rune UI DSL helpers.
pub struct RhaiHost {
    engine: Engine,
    limits: RhaiLimits,
}

impl Default for RhaiHost {
    fn default() -> Self {
        Self::new(RhaiLimits::default())
    }
}

impl RhaiHost {
    pub fn new(limits: RhaiLimits) -> Self {
        let mut engine = Engine::new();
        engine.set_max_operations(limits.max_operations);
        engine.set_max_call_levels(limits.max_call_levels);
        engine.set_max_expr_depths(limits.max_expr_depth, limits.max_function_expr_depth);
        engine.set_max_string_size(limits.max_string_size);
        engine.set_max_array_size(limits.max_array_size);
        engine.set_max_map_size(limits.max_map_size);
        engine.disable_symbol("eval");

        register_ui_builders(&mut engine);

        Self { engine, limits }
    }

    pub fn limits(&self) -> RhaiLimits {
        self.limits
    }

    /// Compile a `.rhai` plugin script into a reusable `RhaiPluginInstance`.
    pub fn compile_plugin(
        &self,
        plugin_id: impl Into<String>,
        script: &str,
        initial_state: BTreeMap<String, Value>,
    ) -> ExtResult<RhaiPluginInstance> {
        let id = plugin_id.into();
        let ast = self
            .engine
            .compile(script)
            .map_err(|err| ExtError::RhaiError {
                plugin_id: id.clone(),
                message: err.to_string(),
            })?;
        Ok(RhaiPluginInstance {
            plugin_id: id,
            ast,
            state: json_object_to_rhai_map(&initial_state),
        })
    }

    /// Evaluate an ad-hoc Rhai snippet (used by `ui.run_script`) with `state`, `telemetry`, and `theme` in scope.
    pub fn eval_adhoc(
        &self,
        script: &str,
        state: &BTreeMap<String, Value>,
        telemetry: &ExtTelemetry,
        theme: &ThemeSheet,
    ) -> ExtResult<(Value, Option<UiNodeSpec>)> {
        let ast = self
            .engine
            .compile(script)
            .map_err(|err| ExtError::RhaiError {
                plugin_id: "<ui.run_script>".into(),
                message: err.to_string(),
            })?;
        let mut scope = Scope::new();
        scope.push("state", json_object_to_rhai_map(state));
        scope.push("telemetry", telemetry_to_rhai_map(telemetry));
        scope.push("theme", theme_to_rhai_map(theme));

        let raw: Dynamic = self
            .engine
            .eval_ast_with_scope(&mut scope, &ast)
            .map_err(|err| ExtError::RhaiError {
                plugin_id: "<ui.run_script>".into(),
                message: err.to_string(),
            })?;

        let json_val = rhai_dynamic_to_json(&raw)?;
        let maybe_node = if json_val.get("kind").and_then(Value::as_str).is_some() {
            serde_json::from_value::<UiNodeSpec>(json_val.clone()).ok()
        } else {
            None
        };
        Ok((json_val, maybe_node))
    }

    /// Render a `UiNodeSpec` tree from a compiled Rhai plugin.
    pub fn render_plugin(
        &self,
        instance: &mut RhaiPluginInstance,
        telemetry: &ExtTelemetry,
        theme: &ThemeSheet,
    ) -> ExtResult<UiNodeSpec> {
        let arity = instance
            .fn_arity("render")
            .ok_or_else(|| ExtError::RhaiError {
                plugin_id: instance.plugin_id.clone(),
                message: "Rhai plugin must define `fn render(...)`".into(),
            })?;

        let tel_map = telemetry_to_rhai_map(telemetry);
        let theme_map = theme_to_rhai_map(theme);
        let result = match arity {
            0 => instance.call_hook(&self.engine, "render", ())?,
            1 => instance.call_hook(&self.engine, "render", (tel_map,))?,
            2 => instance.call_hook(&self.engine, "render", (tel_map, theme_map))?,
            _ => {
                let state_copy = instance.state.clone();
                instance.call_hook(&self.engine, "render", (state_copy, tel_map, theme_map))?
            }
        };

        let json_val = rhai_dynamic_to_json(&result)?;
        let node: UiNodeSpec =
            serde_json::from_value(json_val).map_err(|err| ExtError::RhaiError {
                plugin_id: instance.plugin_id.clone(),
                message: format!("render() did not return a valid UiNodeSpec: {err}"),
            })?;
        node.validate()?;
        Ok(node)
    }

    /// Invoke `on_action` if defined by the Rhai plugin.
    pub fn dispatch_action(
        &self,
        instance: &mut RhaiPluginInstance,
        action_id: &str,
        payload: Option<&Value>,
    ) -> ExtResult<Option<Value>> {
        let Some(arity) = instance.fn_arity("on_action") else {
            return Ok(None);
        };
        let action_str: ImmutableString = action_id.into();
        let payload_dyn = payload.map(json_to_rhai_dynamic).unwrap_or(Dynamic::UNIT);
        let out = match arity {
            1 => instance.call_hook(&self.engine, "on_action", (action_str,))?,
            2 => instance.call_hook(&self.engine, "on_action", (action_str, payload_dyn))?,
            _ => {
                let state_copy = instance.state.clone();
                instance.call_hook(
                    &self.engine,
                    "on_action",
                    (state_copy, action_str, payload_dyn),
                )?
            }
        };
        if out.is_unit() {
            Ok(None)
        } else {
            Ok(Some(rhai_dynamic_to_json(&out)?))
        }
    }

    /// Invoke `on_session_start` lifecycle hook if defined.
    pub fn notify_session_start(
        &self,
        instance: &mut RhaiPluginInstance,
        session_id: &str,
    ) -> ExtResult<()> {
        let Some(arity) = instance.fn_arity("on_session_start") else {
            return Ok(());
        };
        let sid: ImmutableString = session_id.into();
        if arity == 0 {
            let _ = instance.call_hook(&self.engine, "on_session_start", ())?;
        } else {
            let _ = instance.call_hook(&self.engine, "on_session_start", (sid,))?;
        }
        Ok(())
    }

    /// Invoke `on_token` lifecycle hook if defined.
    pub fn notify_token(
        &self,
        instance: &mut RhaiPluginInstance,
        token_text: &str,
        total_tokens: u64,
    ) -> ExtResult<()> {
        let Some(arity) = instance.fn_arity("on_token") else {
            return Ok(());
        };
        let tok: ImmutableString = token_text.into();
        let count = i64::try_from(total_tokens).unwrap_or(i64::MAX);
        match arity {
            0 => {
                let _ = instance.call_hook(&self.engine, "on_token", ())?;
            }
            1 => {
                let _ = instance.call_hook(&self.engine, "on_token", (tok,))?;
            }
            _ => {
                let _ = instance.call_hook(&self.engine, "on_token", (tok, count))?;
            }
        }
        Ok(())
    }

    /// Invoke `on_telemetry` lifecycle hook if defined.
    pub fn notify_telemetry(
        &self,
        instance: &mut RhaiPluginInstance,
        telemetry: &ExtTelemetry,
    ) -> ExtResult<()> {
        let Some(arity) = instance.fn_arity("on_telemetry") else {
            return Ok(());
        };
        let tel_map = telemetry_to_rhai_map(telemetry);
        match arity {
            0 => {
                let _ = instance.call_hook(&self.engine, "on_telemetry", ())?;
            }
            1 => {
                let _ = instance.call_hook(&self.engine, "on_telemetry", (tel_map,))?;
            }
            _ => {
                let state_copy = instance.state.clone();
                let res =
                    instance.call_hook(&self.engine, "on_telemetry", (state_copy, tel_map))?;
                if let Some(updated_map) = res.try_cast::<Map>() {
                    instance.state = updated_map;
                }
            }
        }
        Ok(())
    }
}

/// Compiled per-plugin Rhai AST paired with persistent reactive `state` (bound as `this` in hooks).
pub struct RhaiPluginInstance {
    pub plugin_id: String,
    ast: AST,
    state: Map,
}

impl RhaiPluginInstance {
    pub fn state_json(&self) -> ExtResult<BTreeMap<String, Value>> {
        let val = rhai_dynamic_to_json(&Dynamic::from_map(self.state.clone()))?;
        match val {
            Value::Object(map) => Ok(map.into_iter().collect()),
            _ => Ok(BTreeMap::new()),
        }
    }

    pub fn patch_state(&mut self, patch: &BTreeMap<String, Value>) {
        for (k, v) in patch {
            self.state
                .insert(k.as_str().into(), json_to_rhai_dynamic(v));
        }
    }

    fn fn_arity(&self, name: &str) -> Option<usize> {
        self.ast
            .iter_functions()
            .find(|f| f.name == name)
            .map(|f| f.params.len())
    }

    fn call_hook<A>(&mut self, engine: &Engine, fn_name: &str, args: A) -> ExtResult<Dynamic>
    where
        A: rhai::FuncArgs,
    {
        let mut scope = Scope::new();
        let mut this_ptr = Dynamic::from_map(self.state.clone());
        let options = CallFnOptions::new()
            .eval_ast(false)
            .rewind_scope(false)
            .bind_this_ptr(&mut this_ptr);

        let out = engine
            .call_fn_with_options::<Dynamic>(options, &mut scope, &self.ast, fn_name, args)
            .map_err(|err| ExtError::RhaiError {
                plugin_id: self.plugin_id.clone(),
                message: format!("{fn_name} failed: {err}"),
            })?;

        if let Some(updated_state) = this_ptr.try_cast::<Map>() {
            self.state = updated_state;
        }
        Ok(out)
    }
}

fn register_ui_builders(engine: &mut Engine) {
    // Layout containers: col / row / card / scroll / divider / spacer
    engine.register_fn("col", |children: Array| -> Map {
        let mut m = Map::new();
        m.insert("kind".into(), Dynamic::from("col"));
        m.insert("gap".into(), Dynamic::from("sm"));
        m.insert("children".into(), Dynamic::from_array(children));
        m
    });
    engine.register_fn("col_gap", |gap: ImmutableString, children: Array| -> Map {
        let mut m = Map::new();
        m.insert("kind".into(), Dynamic::from("col"));
        m.insert("gap".into(), Dynamic::from(gap));
        m.insert("children".into(), Dynamic::from_array(children));
        m
    });
    engine.register_fn("row", |children: Array| -> Map {
        let mut m = Map::new();
        m.insert("kind".into(), Dynamic::from("row"));
        m.insert("gap".into(), Dynamic::from("sm"));
        m.insert("children".into(), Dynamic::from_array(children));
        m
    });
    engine.register_fn("row_gap", |gap: ImmutableString, children: Array| -> Map {
        let mut m = Map::new();
        m.insert("kind".into(), Dynamic::from("row"));
        m.insert("gap".into(), Dynamic::from(gap));
        m.insert("children".into(), Dynamic::from_array(children));
        m
    });
    engine.register_fn("card", |title: ImmutableString, children: Array| -> Map {
        let mut m = Map::new();
        m.insert("kind".into(), Dynamic::from("card"));
        m.insert("title".into(), Dynamic::from(title));
        m.insert("children".into(), Dynamic::from_array(children));
        m
    });
    engine.register_fn(
        "card_sub",
        |title: ImmutableString, subtitle: ImmutableString, children: Array| -> Map {
            let mut m = Map::new();
            m.insert("kind".into(), Dynamic::from("card"));
            m.insert("title".into(), Dynamic::from(title));
            m.insert("subtitle".into(), Dynamic::from(subtitle));
            m.insert("children".into(), Dynamic::from_array(children));
            m
        },
    );

    // Typography & badges
    engine.register_fn("text", |content: Dynamic| -> Map {
        let mut m = Map::new();
        m.insert("kind".into(), Dynamic::from("text"));
        m.insert("text".into(), Dynamic::from(content.to_string()));
        m
    });
    engine.register_fn(
        "text_styled",
        |content: Dynamic, size: ImmutableString, tone: ImmutableString| -> Map {
            let mut m = Map::new();
            m.insert("kind".into(), Dynamic::from("text"));
            m.insert("text".into(), Dynamic::from(content.to_string()));
            m.insert("size".into(), Dynamic::from(size));
            m.insert("tone".into(), Dynamic::from(tone));
            m
        },
    );
    engine.register_fn("badge", |label: Dynamic, tone: ImmutableString| -> Map {
        let mut m = Map::new();
        m.insert("kind".into(), Dynamic::from("badge"));
        m.insert("label".into(), Dynamic::from(label.to_string()));
        m.insert("tone".into(), Dynamic::from(tone));
        m
    });

    // Telemetry & visualization widgets: metric / progress / sparkline
    engine.register_fn("metric", |label: ImmutableString, value: Dynamic| -> Map {
        let mut m = Map::new();
        m.insert("kind".into(), Dynamic::from("metric"));
        m.insert("label".into(), Dynamic::from(label));
        m.insert("value".into(), Dynamic::from(value.to_string()));
        m
    });
    engine.register_fn(
        "metric_unit",
        |label: ImmutableString,
         value: Dynamic,
         unit: ImmutableString,
         tone: ImmutableString|
         -> Map {
            let mut m = Map::new();
            m.insert("kind".into(), Dynamic::from("metric"));
            m.insert("label".into(), Dynamic::from(label));
            m.insert("value".into(), Dynamic::from(value.to_string()));
            m.insert("unit".into(), Dynamic::from(unit));
            m.insert("tone".into(), Dynamic::from(tone));
            m
        },
    );
    engine.register_fn(
        "progress",
        |label: ImmutableString, value: Dynamic, max: Dynamic| -> Map {
            let mut m = Map::new();
            m.insert("kind".into(), Dynamic::from("progress_bar"));
            m.insert("label".into(), Dynamic::from(label));
            m.insert("value".into(), Dynamic::from_float(dyn_to_f64(&value)));
            m.insert(
                "max".into(),
                Dynamic::from_float(dyn_to_f64(&max).max(0.0001)),
            );
            m
        },
    );
    engine.register_fn(
        "progress_toned",
        |label: ImmutableString, value: Dynamic, max: Dynamic, tone: ImmutableString| -> Map {
            let mut m = Map::new();
            m.insert("kind".into(), Dynamic::from("progress_bar"));
            m.insert("label".into(), Dynamic::from(label));
            m.insert("value".into(), Dynamic::from_float(dyn_to_f64(&value)));
            m.insert(
                "max".into(),
                Dynamic::from_float(dyn_to_f64(&max).max(0.0001)),
            );
            m.insert("tone".into(), Dynamic::from(tone));
            m
        },
    );
    engine.register_fn(
        "sparkline",
        |label: ImmutableString, points: Array| -> Map {
            let normalized: Array = points
                .into_iter()
                .map(|p| Dynamic::from_float(dyn_to_f64(&p)))
                .collect();
            let mut m = Map::new();
            m.insert("kind".into(), Dynamic::from("sparkline"));
            m.insert("label".into(), Dynamic::from(label));
            m.insert("points".into(), Dynamic::from_array(normalized));
            m
        },
    );
    engine.register_fn(
        "sparkline_toned",
        |label: ImmutableString, points: Array, tone: ImmutableString| -> Map {
            let normalized: Array = points
                .into_iter()
                .map(|p| Dynamic::from_float(dyn_to_f64(&p)))
                .collect();
            let mut m = Map::new();
            m.insert("kind".into(), Dynamic::from("sparkline"));
            m.insert("label".into(), Dynamic::from(label));
            m.insert("points".into(), Dynamic::from_array(normalized));
            m.insert("tone".into(), Dynamic::from(tone));
            m
        },
    );

    // Interactive controls: button / toggle / input
    engine.register_fn(
        "button",
        |label: ImmutableString, action_id: ImmutableString| -> Map {
            let mut m = Map::new();
            m.insert("kind".into(), Dynamic::from("button"));
            m.insert("label".into(), Dynamic::from(label));
            m.insert("action_id".into(), Dynamic::from(action_id));
            m
        },
    );
    engine.register_fn(
        "button_variant",
        |label: ImmutableString, action_id: ImmutableString, variant: ImmutableString| -> Map {
            let mut m = Map::new();
            m.insert("kind".into(), Dynamic::from("button"));
            m.insert("label".into(), Dynamic::from(label));
            m.insert("action_id".into(), Dynamic::from(action_id));
            m.insert("variant".into(), Dynamic::from(variant));
            m
        },
    );
    engine.register_fn(
        "toggle",
        |label: ImmutableString, checked: bool, action_id: ImmutableString| -> Map {
            let mut m = Map::new();
            m.insert("kind".into(), Dynamic::from("toggle"));
            m.insert("label".into(), Dynamic::from(label));
            m.insert("checked".into(), Dynamic::from_bool(checked));
            m.insert("action_id".into(), Dynamic::from(action_id));
            m
        },
    );
    engine.register_fn(
        "input",
        |placeholder: ImmutableString, value: ImmutableString, action_id: ImmutableString| -> Map {
            let mut m = Map::new();
            m.insert("kind".into(), Dynamic::from("input"));
            m.insert("placeholder".into(), Dynamic::from(placeholder));
            m.insert("value".into(), Dynamic::from(value));
            m.insert("action_id".into(), Dynamic::from(action_id));
            m
        },
    );

    // Data & structure: code_block / table / divider / scroll / spacer
    engine.register_fn(
        "code_block",
        |code: ImmutableString, language: ImmutableString| -> Map {
            let mut m = Map::new();
            m.insert("kind".into(), Dynamic::from("code_block"));
            m.insert("code".into(), Dynamic::from(code));
            m.insert("language".into(), Dynamic::from(language));
            m
        },
    );
    engine.register_fn("table", |headers: Array, rows: Array| -> Map {
        let mut m = Map::new();
        m.insert("kind".into(), Dynamic::from("table"));
        m.insert("headers".into(), Dynamic::from_array(headers));
        m.insert("rows".into(), Dynamic::from_array(rows));
        m
    });
    engine.register_fn("divider", || -> Map {
        let mut m = Map::new();
        m.insert("kind".into(), Dynamic::from("divider"));
        m
    });
    engine.register_fn("scroll", |max_height: Dynamic, children: Array| -> Map {
        let mut m = Map::new();
        m.insert("kind".into(), Dynamic::from("scroll"));
        m.insert(
            "max_height".into(),
            Dynamic::from_float(dyn_to_f64(&max_height)),
        );
        m.insert("children".into(), Dynamic::from_array(children));
        m
    });
    engine.register_fn("spacer", |size: Dynamic| -> Map {
        let mut m = Map::new();
        m.insert("kind".into(), Dynamic::from("spacer"));
        m.insert("size".into(), Dynamic::from_float(dyn_to_f64(&size)));
        m
    });

    // Numeric formatting helper for clean HUD metrics inside Rhai scripts
    engine.register_fn(
        "fmt_fixed",
        |val: Dynamic, decimals: i64| -> ImmutableString {
            let num = dyn_to_f64(&val);
            let prec = usize::try_from(decimals.clamp(0, 6)).unwrap_or(2);
            format!("{num:.prec$}").into()
        },
    );
}

fn dyn_to_f64(val: &Dynamic) -> f64 {
    if let Ok(f) = val.as_float() {
        f
    } else if let Ok(i) = val.as_int() {
        i as f64
    } else {
        val.to_string().parse::<f64>().unwrap_or(0.0)
    }
}

fn telemetry_to_rhai_map(telemetry: &ExtTelemetry) -> Map {
    json_to_rhai_dynamic(&telemetry.to_json_value())
        .try_cast::<Map>()
        .unwrap_or_default()
}

fn theme_to_rhai_map(theme: &ThemeSheet) -> Map {
    let mut m = Map::new();
    m.insert("id".into(), Dynamic::from(theme.id.clone()));
    m.insert("name".into(), Dynamic::from(theme.name.clone()));
    m.insert(
        "variant".into(),
        Dynamic::from(theme.variant.as_str().to_string()),
    );
    m.insert("bg".into(), Dynamic::from(theme.palette.bg.clone()));
    m.insert(
        "surface".into(),
        Dynamic::from(theme.palette.surface.clone()),
    );
    m.insert("accent".into(), Dynamic::from(theme.palette.accent.clone()));
    m.insert(
        "success".into(),
        Dynamic::from(theme.palette.success.clone()),
    );
    m.insert(
        "warning".into(),
        Dynamic::from(theme.palette.warning.clone()),
    );
    m.insert("danger".into(), Dynamic::from(theme.palette.danger.clone()));
    m
}

fn json_object_to_rhai_map(obj: &BTreeMap<String, Value>) -> Map {
    let mut map = Map::new();
    for (k, v) in obj {
        map.insert(k.as_str().into(), json_to_rhai_dynamic(v));
    }
    map
}

pub fn json_to_rhai_dynamic(val: &Value) -> Dynamic {
    match val {
        Value::Null => Dynamic::UNIT,
        Value::Bool(b) => Dynamic::from_bool(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Dynamic::from_int(i)
            } else if let Some(u) = n.as_u64() {
                if let Ok(i) = i64::try_from(u) {
                    Dynamic::from_int(i)
                } else {
                    Dynamic::from_float(u as f64)
                }
            } else if let Some(f) = n.as_f64() {
                Dynamic::from_float(f)
            } else {
                Dynamic::UNIT
            }
        }
        Value::String(s) => Dynamic::from(s.clone()),
        Value::Array(items) => {
            let arr: Array = items.iter().map(json_to_rhai_dynamic).collect();
            Dynamic::from_array(arr)
        }
        Value::Object(entries) => {
            let mut map = Map::new();
            for (k, v) in entries {
                map.insert(k.as_str().into(), json_to_rhai_dynamic(v));
            }
            Dynamic::from_map(map)
        }
    }
}

pub fn rhai_dynamic_to_json(val: &Dynamic) -> ExtResult<Value> {
    if val.is_unit() {
        return Ok(Value::Null);
    }
    if let Ok(b) = val.as_bool() {
        return Ok(Value::Bool(b));
    }
    if let Ok(i) = val.as_int() {
        return Ok(Value::from(i));
    }
    if let Ok(f) = val.as_float() {
        return serde_json::Number::from_f64(f)
            .map(Value::Number)
            .ok_or_else(|| ExtError::Validation("non-finite float returned from Rhai".into()));
    }
    if let Ok(s) = val.clone().into_immutable_string() {
        return Ok(Value::String(s.into_owned()));
    }
    if let Some(arr) = val.clone().try_cast::<Array>() {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(rhai_dynamic_to_json(&item)?);
        }
        return Ok(Value::Array(out));
    }
    if let Some(map) = val.clone().try_cast::<Map>() {
        let mut out = serde_json::Map::with_capacity(map.len());
        for (k, v) in map {
            out.insert(k.into(), rhai_dynamic_to_json(&v)?);
        }
        return Ok(Value::Object(out));
    }
    Ok(Value::String(val.to_string()))
}
