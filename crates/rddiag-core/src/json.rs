//! Minimal zero-dependency JSON parser and serializer for `rddiag-core` and `rddiag-cli`.

use std::collections::BTreeMap;
use std::fmt;

use crate::error::RddiagError;

/// Dynamically typed JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON finite floating-point number.
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object with deterministic key ordering.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Parses a JSON string into a [`JsonValue`].
    pub fn parse(input: &str) -> Result<Self, RddiagError> {
        let mut parser = Parser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let val = parser.parse_value()?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(RddiagError::ParseError(format!(
                "trailing characters at byte {}",
                parser.pos
            )));
        }
        Ok(val)
    }

    /// Serializes to compact JSON.
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out);
        out
    }

    /// Serializes to pretty-printed JSON.
    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        self.write_pretty(&mut out, 0);
        out.push('\n');
        out
    }

    /// Looks up a field on an object.
    pub fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    /// Extracts an `f64` from a number.
    pub fn as_f64(&self) -> Result<f64, RddiagError> {
        match self {
            Self::Number(v) if v.is_finite() => Ok(*v),
            other => Err(RddiagError::ParseError(format!(
                "expected finite number, got {other:?}"
            ))),
        }
    }

    /// Extracts a `usize` from a non-negative integer number.
    pub fn as_usize(&self) -> Result<usize, RddiagError> {
        let v = self.as_f64()?;
        if v < 0.0 || v.fract() != 0.0 || v >= usize::MAX as f64 || v >= 2.0_f64.powi(53) {
            return Err(RddiagError::ParseError(format!(
                "expected non-negative integer, got {v}"
            )));
        }
        Ok(v.round() as usize)
    }

    /// Extracts a string slice.
    pub fn as_str(&self) -> Result<&str, RddiagError> {
        match self {
            Self::String(s) => Ok(s.as_str()),
            other => Err(RddiagError::ParseError(format!(
                "expected string, got {other:?}"
            ))),
        }
    }

    /// Extracts a boolean.
    pub fn as_bool(&self) -> Result<bool, RddiagError> {
        match self {
            Self::Bool(b) => Ok(*b),
            other => Err(RddiagError::ParseError(format!(
                "expected bool, got {other:?}"
            ))),
        }
    }

    /// Extracts a slice of [`JsonValue`] from an array.
    pub fn as_array(&self) -> Result<&[JsonValue], RddiagError> {
        match self {
            Self::Array(arr) => Ok(arr.as_slice()),
            other => Err(RddiagError::ParseError(format!(
                "expected array, got {other:?}"
            ))),
        }
    }

    /// Extracts a `Vec<f64>` from a JSON array.
    pub fn as_f64_vec(&self) -> Result<Vec<f64>, RddiagError> {
        let arr = self.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(item.as_f64()?);
        }
        Ok(out)
    }

    /// Extracts a `Vec<i64>` from a JSON array.
    pub fn as_i64_vec(&self) -> Result<Vec<i64>, RddiagError> {
        let arr = self.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let v = item.as_f64()?;
            if v.fract() != 0.0 || v.abs() >= 2.0_f64.powi(53) {
                return Err(RddiagError::ParseError(
                    "expected exactly representable integer identifier".into(),
                ));
            }
            out.push(v as i64);
        }
        Ok(out)
    }

    /// Extracts a required object field as `Vec<f64>`.
    pub fn field_f64_vec(&self, key: &str) -> Result<Vec<f64>, RddiagError> {
        self.get(key)
            .ok_or_else(|| RddiagError::InvalidInput(format!("missing required field '{key}'")))?
            .as_f64_vec()
    }

    /// Extracts an optional object field as `f64`.
    pub fn opt_f64(&self, key: &str) -> Result<Option<f64>, RddiagError> {
        match self.get(key) {
            None | Some(Self::Null) => Ok(None),
            Some(v) => Ok(Some(v.as_f64()?)),
        }
    }

    /// Extracts an optional object field as `usize`.
    pub fn opt_usize(&self, key: &str) -> Result<Option<usize>, RddiagError> {
        match self.get(key) {
            None | Some(Self::Null) => Ok(None),
            Some(v) => Ok(Some(v.as_usize()?)),
        }
    }

    /// Extracts an optional object field as `&str`.
    pub fn opt_str(&self, key: &str) -> Result<Option<&str>, RddiagError> {
        match self.get(key) {
            None | Some(Self::Null) => Ok(None),
            Some(v) => Ok(Some(v.as_str()?)),
        }
    }

    /// Extracts an optional object field as `bool`.
    pub fn opt_bool(&self, key: &str) -> Result<Option<bool>, RddiagError> {
        match self.get(key) {
            None | Some(Self::Null) => Ok(None),
            Some(v) => Ok(Some(v.as_bool()?)),
        }
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Number(v) => {
                if v.is_finite() {
                    if (*v - v.round()).abs() == 0.0 && v.abs() < 1e15 {
                        if *v == 0.0 {
                            out.push('0');
                        } else {
                            out.push_str(&format!("{:.0}", v));
                        }
                    } else {
                        out.push_str(&format!("{v}"));
                    }
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => write_escaped_str(s, out),
            Self::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_compact(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_str(k, out);
                    out.push(':');
                    v.write_compact(out);
                }
                out.push('}');
            }
        }
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        match self {
            Self::Array(arr) if !arr.is_empty() => {
                let all_scalars = arr.iter().all(|v| {
                    matches!(
                        v,
                        Self::Null | Self::Bool(_) | Self::Number(_) | Self::String(_)
                    )
                });
                if all_scalars && arr.len() <= 16 {
                    self.write_compact(out);
                    return;
                }
                out.push_str("[\n");
                for (i, item) in arr.iter().enumerate() {
                    for _ in 0..(indent + 2) {
                        out.push(' ');
                    }
                    item.write_pretty(out, indent + 2);
                    if i + 1 < arr.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push(']');
            }
            Self::Object(map) if !map.is_empty() => {
                out.push_str("{\n");
                for (i, (k, v)) in map.iter().enumerate() {
                    for _ in 0..(indent + 2) {
                        out.push(' ');
                    }
                    write_escaped_str(k, out);
                    out.push_str(": ");
                    v.write_pretty(out, indent + 2);
                    if i + 1 < map.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push('}');
            }
            _ => self.write_compact(out),
        }
    }
}

impl fmt::Display for JsonValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_json_string())
    }
}

fn write_escaped_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Result<u8, RddiagError> {
        let b = self
            .bytes
            .get(self.pos)
            .copied()
            .ok_or_else(|| RddiagError::ParseError("unexpected end of JSON input".into()))?;
        self.pos += 1;
        Ok(b)
    }

    fn parse_value(&mut self) -> Result<JsonValue, RddiagError> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| RddiagError::ParseError("empty JSON input".into()))?;
        match b {
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(JsonValue::Null)
            }
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            b'"' => Ok(JsonValue::String(self.parse_string()?)),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(RddiagError::ParseError(format!(
                "unexpected byte '{}' at pos {}",
                other as char, self.pos
            ))),
        }
    }

    fn expect_bytes(&mut self, expected: &[u8]) -> Result<(), RddiagError> {
        if self.bytes[self.pos..].starts_with(expected) {
            self.pos += expected.len();
            Ok(())
        } else {
            Err(RddiagError::ParseError(format!(
                "expected keyword at pos {}",
                self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String, RddiagError> {
        let q = self.next()?;
        if q != b'"' {
            return Err(RddiagError::ParseError("expected opening quote".into()));
        }
        let mut s = String::new();
        loop {
            let b = self.next()?;
            match b {
                b'"' => return Ok(s),
                b'\\' => {
                    let esc = self.next()?;
                    match esc {
                        b'"' => s.push('"'),
                        b'\\' => s.push('\\'),
                        b'/' => s.push('/'),
                        b'b' => s.push('\u{0008}'),
                        b'f' => s.push('\u{000C}'),
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'u' => {
                            let hex = self.read_hex4()?;
                            if let Some(ch) = char::from_u32(hex) {
                                s.push(ch);
                            } else {
                                return Err(RddiagError::ParseError(
                                    "invalid unicode escape".into(),
                                ));
                            }
                        }
                        other => {
                            return Err(RddiagError::ParseError(format!(
                                "invalid escape \\{}",
                                other as char
                            )))
                        }
                    }
                }
                other if other < 0x80 => s.push(other as char),
                _ => {
                    // Multi-byte UTF-8 sequence starting at self.pos - 1
                    let start = self.pos - 1;
                    let mut end = self.pos;
                    while end < self.bytes.len() && (self.bytes[end] & 0xC0) == 0x80 {
                        end += 1;
                    }
                    let slice = std::str::from_utf8(&self.bytes[start..end])
                        .map_err(|_| RddiagError::ParseError("invalid UTF-8 in string".into()))?;
                    s.push_str(slice);
                    self.pos = end;
                }
            }
        }
    }

    fn read_hex4(&mut self) -> Result<u32, RddiagError> {
        let mut val = 0u32;
        for _ in 0..4 {
            let b = self.next()?;
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u32,
                b'a'..=b'f' => (b - b'a' + 10) as u32,
                b'A'..=b'F' => (b - b'A' + 10) as u32,
                _ => return Err(RddiagError::ParseError("invalid \\uXXXX hex digit".into())),
            };
            val = (val << 4) | d;
        }
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue, RddiagError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| RddiagError::ParseError("invalid UTF-8 in number".into()))?;
        let val: f64 = s
            .parse()
            .map_err(|_| RddiagError::ParseError(format!("invalid number '{s}'")))?;
        if !val.is_finite() {
            return Err(RddiagError::ParseError(format!("non-finite number '{s}'")));
        }
        Ok(JsonValue::Number(val))
    }

    fn parse_array(&mut self) -> Result<JsonValue, RddiagError> {
        let _ = self.next()?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.next()? {
                b',' => continue,
                b']' => return Ok(JsonValue::Array(items)),
                other => {
                    return Err(RddiagError::ParseError(format!(
                        "expected ',' or ']' in array, got '{}'",
                        other as char
                    )))
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, RddiagError> {
        let _ = self.next()?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            let colon = self.next()?;
            if colon != b':' {
                return Err(RddiagError::ParseError(format!(
                    "expected ':' after object key, got '{}'",
                    colon as char
                )));
            }
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.next()? {
                b',' => continue,
                b'}' => return Ok(JsonValue::Object(map)),
                other => {
                    return Err(RddiagError::ParseError(format!(
                        "expected ',' or '}}' in object, got '{}'",
                        other as char
                    )))
                }
            }
        }
    }
}
