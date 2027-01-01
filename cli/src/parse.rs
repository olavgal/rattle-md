//! Zero-dependency parser for JSON and TOML simulation specifications.
//!
//! Both formats decode into the same [`Value`] tree so users can author human-readable `.toml`
//! files while local LLMs can emit schema-constrained `.json` directly.

use std::fmt::Write as _;

/// A dynamically typed configuration value parsed from JSON or TOML.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<Value>),
    Table(Vec<(String, Value)>),
}

impl Value {
    pub fn as_table(&self) -> Option<&[(String, Value)]> {
        match self {
            Value::Table(entries) => Some(entries),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(v) => Some(*v),
            // In the JSON schema, 1000.0 is also an integer.
            Value::Float(v) if v.fract() == 0.0 && v.abs() < 9.0e15 => Some(*v as i64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Float(v) => Some(*v),
            Value::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.as_table()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }
}

pub fn write_json_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Parses either JSON (when content starts with `{`) or TOML.
pub fn parse_document(text: &str, hint_ext: Option<&str>) -> Result<Value, String> {
    let trimmed = text.trim_start();
    if hint_ext == Some("json") || trimmed.starts_with('{') {
        parse_json(trimmed)
    } else {
        parse_toml(text)
    }
}

/// The largest number of lists and tables in each other. Without a limit, a faulty file uses all of the stack.
const MAX_DEPTH: usize = 64;

// ----------------------------------------------------------------------------- JSON parser
pub fn parse_json(src: &str) -> Result<Value, String> {
    let mut p = JsonParser {
        bytes: src.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing characters in JSON at byte {}", p.pos));
    }
    Ok(val)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<Value, String> {
        self.skip_ws();
        match self.peek() {
            Some(c @ (b'{' | b'[')) => {
                self.depth += 1;
                if self.depth > MAX_DEPTH {
                    return Err(format!(
                        "more than {MAX_DEPTH} levels of '[' and '{{' in JSON"
                    ));
                }
                let value = if c == b'{' {
                    self.parse_object()
                } else {
                    self.parse_array()
                };
                self.depth -= 1;
                value
            }
            Some(b'"') => self.parse_string().map(Value::Str),
            Some(b't') => self.expect_lit(b"true", Value::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", Value::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", Value::Null),
            Some(c) if c == b'-' || c.is_ascii_digit() => self.parse_number(),
            Some(c) => Err(format!(
                "unexpected byte '{}' in JSON at byte {}",
                c as char, self.pos
            )),
            None => Err("unexpected end of JSON input".to_string()),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: Value) -> Result<Value, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid JSON literal at byte {}", self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err("unterminated escape sequence in JSON string".to_string());
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err("short \\u escape in JSON string".to_string());
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| "invalid UTF-8 in \\u escape".to_string())?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| format!("invalid \\u escape: {hex}"))?;
                            let ch = char::from_u32(code)
                                .ok_or_else(|| format!("invalid Unicode scalar: {code:#x}"))?;
                            out.push(ch);
                            self.pos += 4;
                        }
                        other => {
                            return Err(format!("unknown JSON escape '\\{}'", other as char));
                        }
                    }
                }
                c if c < 0x80 => out.push(c as char),
                _ => {
                    // Decode UTF-8 multi-byte sequence from slice.
                    let start = self.pos - 1;
                    let s = std::str::from_utf8(&self.bytes[start..])
                        .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                    let ch = s.chars().next().unwrap();
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<Value, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.pos += 1;
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        let tok = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 in number".to_string())?;
        if is_float {
            let v: f64 = tok
                .parse()
                .map_err(|_| format!("invalid JSON float: {tok}"))?;
            Ok(Value::Float(v))
        } else {
            let v: i64 = tok
                .parse()
                .map_err(|_| format!("invalid JSON integer: {tok}"))?;
            Ok(Value::Int(v))
        }
    }

    fn parse_array(&mut self) -> Result<Value, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Value::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Value::Array(items));
                }
                _ => {
                    return Err(format!(
                        "expected ',' or ']' in JSON array at byte {}",
                        self.pos
                    ));
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<Value, String> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Value::Table(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!(
                    "expected string key in JSON object at byte {}",
                    self.pos
                ));
            }
            let key = self.parse_string()?;
            if entries.iter().any(|(k, _): &(String, Value)| *k == key) {
                return Err(format!(
                    "key '{key}' occurs two times in a JSON object at byte {}",
                    self.pos
                ));
            }
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!(
                    "expected ':' after key '{key}' at byte {}",
                    self.pos
                ));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Value::Table(entries));
                }
                _ => {
                    return Err(format!(
                        "expected ',' or '}}' in JSON object at byte {}",
                        self.pos
                    ));
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------- TOML parser
/// Parses a clean TOML document (tables, dotted keys, arrays of tables, inline tables, arrays, strings, numbers, booleans).
pub fn parse_toml(src: &str) -> Result<Value, String> {
    let mut root = Value::Table(Vec::new());
    let mut current_path: Vec<String> = Vec::new();
    let mut current_is_array = false;

    let lines: Vec<&str> = src.lines().collect();
    let mut idx = 0usize;
    while idx < lines.len() {
        let line = strip_toml_comment(lines[idx]).trim();
        let line_no = idx + 1;
        idx += 1;
        if line.is_empty() {
            continue;
        }
        if line.starts_with("[[") {
            let inner = line
                .strip_prefix("[[")
                .and_then(|s| s.strip_suffix("]]"))
                .ok_or_else(|| format!("line {line_no}: malformed array-of-tables header"))?
                .trim();
            let path = split_key_path(inner, line_no)?;
            ensure_array_table(&mut root, &path, line_no)?;
            current_path = path;
            current_is_array = true;
            continue;
        }
        if line.starts_with('[') {
            let inner = line
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .ok_or_else(|| format!("line {line_no}: malformed table header"))?
                .trim();
            let path = split_key_path(inner, line_no)?;
            ensure_table(&mut root, &path, line_no)?;
            current_path = path;
            current_is_array = false;
            continue;
        }
        let eq = find_unquoted(line, b'=')
            .ok_or_else(|| format!("line {line_no}: expected `key = value`"))?;
        let key_part = line[..eq].trim();
        let mut val_buf = line[eq + 1..].trim().to_string();
        // Join continuation lines for multi-line arrays or inline tables.
        while bracket_balance(&val_buf)? > 0 {
            if idx >= lines.len() {
                return Err(format!("line {line_no}: unclosed '[' or '{{'"));
            }
            let next = strip_toml_comment(lines[idx]).trim();
            idx += 1;
            if !next.is_empty() {
                val_buf.push(' ');
                val_buf.push_str(next);
            }
        }
        let key_path = split_key_path(key_part, line_no)?;
        let val = parse_toml_value(&val_buf, line_no)?;
        insert_toml_value(
            &mut root,
            &current_path,
            current_is_array,
            &key_path,
            val,
            line_no,
        )?;
    }
    Ok(root)
}

fn strip_toml_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_dq = false;
    let mut in_sq = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_dq {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_dq = false;
            }
        } else if in_sq {
            if b == b'\'' {
                in_sq = false;
            }
        } else if b == b'"' {
            in_dq = true;
        } else if b == b'\'' {
            in_sq = true;
        } else if b == b'#' {
            return &line[..i];
        }
    }
    line
}

fn find_unquoted(s: &str, needle: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut in_dq = false;
    let mut in_sq = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_dq {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_dq = false;
            }
        } else if in_sq {
            if b == b'\'' {
                in_sq = false;
            }
        } else if b == b'"' {
            in_dq = true;
        } else if b == b'\'' {
            in_sq = true;
        } else if b == needle {
            return Some(i);
        }
    }
    None
}

fn bracket_balance(s: &str) -> Result<i32, String> {
    let mut depth = 0i32;
    let mut in_dq = false;
    let mut in_sq = false;
    let mut esc = false;
    for &b in s.as_bytes() {
        if in_dq {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_dq = false;
            }
        } else if in_sq {
            if b == b'\'' {
                in_sq = false;
            }
        } else {
            match b {
                b'"' => in_dq = true,
                b'\'' => in_sq = true,
                b'[' | b'{' => {
                    depth += 1;
                    if depth as usize > MAX_DEPTH {
                        return Err(format!("more than {MAX_DEPTH} levels of '[' and '{{'"));
                    }
                }
                b']' | b'}' => {
                    depth -= 1;
                    if depth < 0 {
                        return Err("unexpected closing ']' or '}'".to_string());
                    }
                }
                _ => {}
            }
        }
    }
    Ok(depth)
}

fn split_key_path(s: &str, line_no: usize) -> Result<Vec<String>, String> {
    let mut parts = Vec::new();
    for raw in s.split('.') {
        let p = raw.trim();
        if p.is_empty() {
            return Err(format!("line {line_no}: empty key segment in '{s}'"));
        }
        if let Some(q) = p.strip_prefix('"').and_then(|x| x.strip_suffix('"')) {
            parts.push(q.to_string());
        } else if let Some(q) = p.strip_prefix('\'').and_then(|x| x.strip_suffix('\'')) {
            parts.push(q.to_string());
        } else {
            parts.push(p.to_string());
        }
    }
    Ok(parts)
}

fn split_top_level(s: &str, delim: u8) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut in_dq = false;
    let mut in_sq = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_dq {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_dq = false;
            }
        } else if in_sq {
            if b == b'\'' {
                in_sq = false;
            }
        } else {
            match b {
                b'"' => in_dq = true,
                b'\'' => in_sq = true,
                b'[' | b'{' => depth += 1,
                b']' | b'}' => depth = depth.saturating_sub(1),
                c if c == delim && depth == 0 => {
                    out.push(s[start..i].trim());
                    start = i + 1;
                }
                _ => {}
            }
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn parse_toml_value(raw: &str, line_no: usize) -> Result<Value, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(format!("line {line_no}: missing value"));
    }
    if s == "true" {
        return Ok(Value::Bool(true));
    }
    if s == "false" {
        return Ok(Value::Bool(false));
    }
    if s.starts_with('"') {
        let mut p = JsonParser {
            bytes: s.as_bytes(),
            pos: 0,
            depth: 0,
        };
        let out = p
            .parse_string()
            .map_err(|e| format!("line {line_no}: {e}"))?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(format!("line {line_no}: trailing characters after string"));
        }
        return Ok(Value::Str(out));
    }
    if let Some(lit) = s.strip_prefix('\'').and_then(|x| x.strip_suffix('\'')) {
        return Ok(Value::Str(lit.to_string()));
    }
    if let Some(inner) = s.strip_prefix('[').and_then(|x| x.strip_suffix(']')) {
        let inner = inner.trim();
        if inner.is_empty() {
            return Ok(Value::Array(Vec::new()));
        }
        let mut items = Vec::new();
        for part in split_top_level(inner, b',') {
            if !part.is_empty() {
                items.push(parse_toml_value(part, line_no)?);
            }
        }
        return Ok(Value::Array(items));
    }
    if let Some(inner) = s.strip_prefix('{').and_then(|x| x.strip_suffix('}')) {
        let inner = inner.trim();
        let mut entries = Vec::new();
        if !inner.is_empty() {
            for part in split_top_level(inner, b',') {
                if part.is_empty() {
                    continue;
                }
                let eq = find_unquoted(part, b'=')
                    .ok_or_else(|| format!("line {line_no}: expected `k = v` in inline table"))?;
                let k = split_key_path(part[..eq].trim(), line_no)?;
                if k.len() != 1 {
                    return Err(format!(
                        "line {line_no}: dotted keys inside inline tables are not supported"
                    ));
                }
                let v = parse_toml_value(part[eq + 1..].trim(), line_no)?;
                entries.push((k[0].clone(), v));
            }
        }
        return Ok(Value::Table(entries));
    }
    let clean: String = s.chars().filter(|&c| c != '_').collect();
    if clean.contains('.') || clean.contains('e') || clean.contains('E') {
        let v: f64 = clean
            .parse()
            .map_err(|_| format!("line {line_no}: invalid float '{s}'"))?;
        Ok(Value::Float(v))
    } else {
        let v: i64 = clean
            .parse()
            .map_err(|_| format!("line {line_no}: invalid value '{s}'"))?;
        Ok(Value::Int(v))
    }
}

fn table_get_or_insert<'a>(
    node: &'a mut Value,
    key: &str,
    default_fn: impl FnOnce() -> Value,
    line_no: usize,
) -> Result<&'a mut Value, String> {
    let entries = match node {
        Value::Table(e) => e,
        _ => {
            return Err(format!(
                "line {line_no}: expected table while accessing '{key}'"
            ));
        }
    };
    if let Some(pos) = entries.iter().position(|(k, _)| k == key) {
        return Ok(&mut entries[pos].1);
    }
    entries.push((key.to_string(), default_fn()));
    Ok(&mut entries.last_mut().unwrap().1)
}

fn ensure_table(root: &mut Value, path: &[String], line_no: usize) -> Result<(), String> {
    let mut cur = root;
    for seg in path {
        cur = table_get_or_insert(cur, seg, || Value::Table(Vec::new()), line_no)?;
    }
    if !matches!(cur, Value::Table(_)) {
        return Err(format!(
            "line {line_no}: '{}' is not a table",
            path.join(".")
        ));
    }
    Ok(())
}

fn ensure_array_table(root: &mut Value, path: &[String], line_no: usize) -> Result<(), String> {
    let mut cur = root;
    for seg in &path[..path.len() - 1] {
        cur = table_get_or_insert(cur, seg, || Value::Table(Vec::new()), line_no)?;
    }
    let last = &path[path.len() - 1];
    let arr = table_get_or_insert(cur, last, || Value::Array(Vec::new()), line_no)?;
    match arr {
        Value::Array(items) => {
            items.push(Value::Table(Vec::new()));
            Ok(())
        }
        _ => Err(format!(
            "line {line_no}: '{}' is not an array of tables",
            path.join(".")
        )),
    }
}

fn insert_toml_value(
    root: &mut Value,
    table_path: &[String],
    is_array: bool,
    key_path: &[String],
    val: Value,
    line_no: usize,
) -> Result<(), String> {
    let mut cur = root;
    for (i, seg) in table_path.iter().enumerate() {
        let is_last = i + 1 == table_path.len();
        cur = table_get_or_insert(
            cur,
            seg,
            || {
                if is_last && is_array {
                    Value::Array(Vec::new())
                } else {
                    Value::Table(Vec::new())
                }
            },
            line_no,
        )?;
        if is_last && is_array {
            cur = match cur {
                Value::Array(items) => items
                    .last_mut()
                    .ok_or_else(|| format!("line {line_no}: empty array table"))?,
                _ => return Err(format!("line {line_no}: expected array of tables")),
            };
        }
    }
    for seg in &key_path[..key_path.len() - 1] {
        cur = table_get_or_insert(cur, seg, || Value::Table(Vec::new()), line_no)?;
    }
    let leaf = &key_path[key_path.len() - 1];
    match cur {
        Value::Table(entries) => {
            if entries.iter().any(|(k, _)| k == leaf) {
                return Err(format!("line {line_no}: duplicate key '{leaf}'"));
            }
            entries.push((leaf.clone(), val));
            Ok(())
        }
        _ => Err(format!(
            "line {line_no}: cannot set key '{leaf}' on non-table"
        )),
    }
}
