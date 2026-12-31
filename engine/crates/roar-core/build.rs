use std::env;
use std::fs;
use std::path::PathBuf;

/// Minimal zero-dependency JSON parser for `core/models.json` `"files"` array,
/// so `roar-core::catalog::MODELS` is generated directly from the single source of truth
/// (`core/models.json`) without duplicating hashes, URLs, or sizes anywhere in `engine/`.
#[derive(Debug)]
enum Json {
    Null,
    Bool(bool),
    Num(u64),
    Str(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect(&mut self, ch: u8) {
        self.skip_ws();
        assert_eq!(
            self.bytes.get(self.pos).copied(),
            Some(ch),
            "expected '{}' at byte {}",
            ch as char,
            self.pos
        );
        self.pos += 1;
    }

    fn parse_value(&mut self) -> Json {
        match self.peek().expect("unexpected EOF in models.json") {
            b'"' => Json::Str(self.parse_string()),
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b't' => {
                assert!(self.bytes[self.pos..].starts_with(b"true"));
                self.pos += 4;
                Json::Bool(true)
            }
            b'f' => {
                assert!(self.bytes[self.pos..].starts_with(b"false"));
                self.pos += 5;
                Json::Bool(false)
            }
            b'n' => {
                assert!(self.bytes[self.pos..].starts_with(b"null"));
                self.pos += 4;
                Json::Null
            }
            b'0'..=b'9' => self.parse_u64(),
            other => panic!("unexpected byte '{}' at {}", other as char, self.pos),
        }
    }

    fn parse_string(&mut self) -> String {
        self.expect(b'"');
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return out;
            }
            if b == b'\\' {
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    _ => panic!("unsupported escape \\{} in models.json", esc as char),
                }
            } else {
                // models.json strings are valid UTF-8.
                let start = self.pos - 1;
                let s = std::str::from_utf8(&self.bytes[start..]).expect("utf8");
                let ch = s.chars().next().expect("char");
                out.push(ch);
                self.pos = start + ch.len_utf8();
            }
        }
        panic!("unterminated string in models.json");
    }

    fn parse_u64(&mut self) -> Json {
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap();
        Json::Num(s.parse::<u64>().unwrap())
    }

    fn parse_array(&mut self) -> Json {
        self.expect(b'[');
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Json::Array(items);
        }
        loop {
            items.push(self.parse_value());
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                other => panic!("expected ',' or ']' in array, got {other:?}"),
            }
        }
        Json::Array(items)
    }

    fn parse_object(&mut self) -> Json {
        self.expect(b'{');
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Json::Object(entries);
        }
        loop {
            let key = self.parse_string();
            self.expect(b':');
            let val = self.parse_value();
            entries.push((key, val));
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                other => panic!("expected ',' or '}}' in object, got {other:?}"),
            }
        }
        Json::Object(entries)
    }
}

fn obj_get<'a>(entries: &'a [(String, Json)], key: &str) -> &'a Json {
    entries
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v)
        .unwrap_or_else(|| panic!("missing key '{key}' in models.json"))
}

fn as_str(v: &Json) -> &str {
    match v {
        Json::Str(s) => s.as_str(),
        _ => panic!("expected string, got {v:?}"),
    }
}

fn as_bool(v: &Json) -> bool {
    match v {
        Json::Bool(b) => *b,
        _ => panic!("expected bool, got {v:?}"),
    }
}

fn as_u64(v: &Json) -> u64 {
    match v {
        Json::Num(n) => *n,
        _ => panic!("expected u64, got {v:?}"),
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let models_json_path = manifest_dir.join("../../../core/models.json");
    println!("cargo:rerun-if-changed={}", models_json_path.display());

    let raw = fs::read_to_string(&models_json_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", models_json_path.display()));
    let root = Parser::new(&raw).parse_value();
    let root_obj = match &root {
        Json::Object(entries) => entries,
        _ => panic!("models.json root must be an object"),
    };
    let files = match obj_get(root_obj, "files") {
        Json::Array(items) => items,
        _ => panic!("models.json 'files' must be an array"),
    };

    let mut code = String::from("pub const MODELS: &[CatalogEntry] = &[\n");
    for item in files {
        let obj = match item {
            Json::Object(entries) => entries,
            _ => panic!("file entry must be an object"),
        };
        let id = as_str(obj_get(obj, "id"));
        let name = as_str(obj_get(obj, "name"));
        let family = as_str(obj_get(obj, "family"));
        let license = as_str(obj_get(obj, "license"));
        let prefix = as_str(obj_get(obj, "prefix"));
        let size = as_u64(obj_get(obj, "size"));
        let sha256 = as_str(obj_get(obj, "sha256"));
        let url = as_str(obj_get(obj, "url"));
        let file_name = format!("{prefix}-{}.gguf", &sha256[..16]);

        let (gpu, gpu_backend) = match obj_get(obj, "gpu") {
            Json::Str(s) if s == "vulkan" => (1, "BackendKind::Vulkan"),
            Json::Bool(false) | Json::Null => (0, "BackendKind::Cpu"),
            other => panic!("unsupported gpu value in models.json: {other:?}"),
        };
        let hints = i32::from(as_bool(obj_get(obj, "hints")));
        let strict = i32::from(as_bool(obj_get(obj, "strict")));
        let (npu, npu_decoder) = match obj_get(obj, "npuDecoder") {
            Json::Str(s) if s == "vulkan" => (1, "BackendKind::Gpu"),
            Json::Str(s) if s == "cpu" => (1, "BackendKind::Cpu"),
            Json::Null => (0, "BackendKind::Cpu"),
            other => panic!("unsupported npuDecoder value in models.json: {other:?}"),
        };

        code.push_str(&format!(
            "    CatalogEntry {{\n        id: {id:?},\n        name: {name:?},\n        family: {family:?},\n        license: {license:?},\n        prefix: {prefix:?},\n        file_name: {file_name:?},\n        size: {size}u64,\n        sha256: {sha256:?},\n        url: {url:?},\n        gpu: {gpu},\n        hints: {hints},\n        strict: {strict},\n        npu: {npu},\n        npu_decoder: {npu_decoder},\n        gpu_backend: {gpu_backend},\n    }},\n"
        ));
    }
    code.push_str("];\n");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    fs::write(out_dir.join("catalog_generated.rs"), code).unwrap();
}
