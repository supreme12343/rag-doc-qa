//! 05-rag-doc-qa: offline TF-IDF retrieval + extractive answering.
//! No crates, no network. Swap `vectorise` for embeddings and the
//! extractive answer for an LLM call later; citations stay the same.
use std::borrow::Cow;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// FxHash-style hasher: std SipHash is needlessly slow for short term keys
/// in a local, non-adversarial index.
#[derive(Default)]
struct FastHasher(u64);
impl FastHasher {
    #[inline]
    fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}
impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            self.add(u64::from_le_bytes(bytes[..8].try_into().unwrap()));
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            self.add(u32::from_le_bytes(bytes[..4].try_into().unwrap()) as u64);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            self.add(b as u64);
        }
    }
    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.add(n as u64);
    }
    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.add(n as u64);
    }
}
type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

/// Stopwords, sorted for binary search (same set as before).
const STOP: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do", "does", "for", "from",
    "how", "i", "in", "is", "it", "of", "on", "or", "that", "the", "they", "this", "to", "was",
    "we", "were", "what", "when", "where", "which", "who", "why", "with", "you",
];

#[derive(Debug, Clone)]
struct Chunk {
    /// Shared per document: cloning a chunk must not re-allocate the name.
    doc: Rc<str>,
    index: usize,
    text: String,
}

#[derive(Debug)]
struct Hit {
    chunk: Chunk,
    score: f64,
}

/// Crude suffix stemmer: enough for "chunking"/"chunks" to meet.
fn stem(w: &str) -> &str {
    for suf in ["ing", "edly", "ed", "es", "s"] {
        if w.len() > suf.len() + 3 && w.ends_with(suf) {
            return &w[..w.len() - suf.len()];
        }
    }
    w
}

/// Call `f` once per stemmed, non-stopword token. ASCII text (the common
/// case) is scanned in place into one reused buffer: no whole-text
/// lowercase copy and no allocation per token. Non-ASCII keeps the exact
/// original Unicode lowercase/split semantics.
fn scan_tokens(text: &str, f: &mut impl FnMut(&str)) {
    if !text.is_ascii() {
        let lower = text.to_lowercase();
        for w in lower.split(|c: char| !c.is_alphanumeric()) {
            if w.len() > 1 && STOP.binary_search(&w).is_err() {
                f(stem(w));
            }
        }
        return;
    }
    let bytes = text.as_bytes();
    let mut buf = String::new();
    let mut i = 0;
    while i < bytes.len() {
        if !bytes[i].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }
        let start = i;
        let mut has_upper = false;
        while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
            has_upper |= bytes[i].is_ascii_uppercase();
            i += 1;
        }
        if i - start <= 1 {
            continue;
        }
        if has_upper {
            buf.clear();
            buf.push_str(&text[start..i]);
            buf.make_ascii_lowercase();
            if STOP.binary_search(&buf.as_str()).is_err() {
                f(stem(&buf));
            }
        } else {
            let w = &text[start..i];
            if STOP.binary_search(&w).is_err() {
                f(stem(w));
            }
        }
    }
}

fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    scan_tokens(text, &mut |t| out.push(t.to_string()));
    out
}

/// Visit each sentence slice of `text` (trimmed, terminator kept): same
/// boundaries as building each sentence char by char, without allocations.
fn scan_sentences<'a>(text: &'a str, f: &mut impl FnMut(&'a str)) {
    if text.is_ascii() {
        // char::is_whitespace over ASCII bytes (note: includes VT).
        let ws = |b: u8| matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r');
        let bytes = text.as_bytes();
        let mut start = 0;
        for (i, &b) in bytes.iter().enumerate() {
            if matches!(b, b'.' | b'!' | b'?') {
                let (mut a, mut z) = (start, i + 1);
                while a < z && ws(bytes[a]) {
                    a += 1;
                }
                while z > a && ws(bytes[z - 1]) {
                    z -= 1;
                }
                if a < z {
                    f(&text[a..z]);
                }
                start = i + 1;
            }
        }
        let (mut a, mut z) = (start, bytes.len());
        while a < z && ws(bytes[a]) {
            a += 1;
        }
        while z > a && ws(bytes[z - 1]) {
            z -= 1;
        }
        if a < z {
            f(&text[a..z]);
        }
        return;
    }
    let mut start = 0;
    for (i, c) in text.char_indices() {
        if matches!(c, '.' | '!' | '?') {
            let end = i + c.len_utf8();
            let s = text[start..end].trim();
            if !s.is_empty() {
                f(s);
            }
            start = end;
        }
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        f(tail);
    }
}

fn sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    scan_sentences(text, &mut |s| out.push(s));
    out
}

/// `split_whitespace().count()` with an ASCII byte-scan fast path.
fn word_count(text: &str) -> usize {
    if !text.is_ascii() {
        return text.split_whitespace().count();
    }
    let mut count = 0;
    let mut in_word = false;
    for &b in text.as_bytes() {
        let ws = matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r');
        if !ws && !in_word {
            count += 1;
        }
        in_word = !ws;
    }
    count
}

/// Pack sentences into chunks of at most `max_words`, never splitting a
/// sentence unless it alone exceeds the budget (then hard-split it).
fn chunk_text(doc: &str, text: &str, max_words: usize) -> Vec<Chunk> {
    let mut raw: Vec<String> = Vec::new();
    let mut cur: Vec<Cow<str>> = Vec::new();
    let mut words = 0usize;
    for para in text.split("\n\n") {
        // Only paragraphs containing '\n' need an owned, space-joined copy;
        // the rest borrow sentence slices straight from the document.
        let owned;
        let mut sents: Vec<Cow<str>> = Vec::new();
        if para.contains('\n') {
            owned = para.replace('\n', " ");
            scan_sentences(owned.trim(), &mut |s| {
                sents.push(Cow::Owned(s.to_string()))
            });
        } else {
            scan_sentences(para.trim(), &mut |s| sents.push(Cow::Borrowed(s)));
        }
        for sent in sents {
            let n = word_count(&sent);
            if n > max_words {
                if !cur.is_empty() {
                    raw.push(cur.join(" "));
                    cur.clear();
                    words = 0;
                }
                let ws: Vec<&str> = sent.split_whitespace().collect();
                for w in ws.chunks(max_words) {
                    raw.push(w.join(" "));
                }
                continue;
            }
            if words + n > max_words && !cur.is_empty() {
                raw.push(cur.join(" "));
                cur.clear();
                words = 0;
            }
            words += n;
            cur.push(sent);
        }
    }
    if !cur.is_empty() {
        raw.push(cur.join(" "));
    }
    let doc: Rc<str> = Rc::from(doc);
    raw.into_iter()
        .enumerate()
        .map(|(index, text)| Chunk {
            doc: Rc::clone(&doc),
            index,
            text,
        })
        .collect()
}

struct Index {
    chunks: Vec<Chunk>,
    /// Term -> id. Ids are assigned in alphabetical term order, so a
    /// vector sorted by id sums in exactly the order the old BTreeMap
    /// vector did (scores stay bit-identical).
    term_ids: FastMap<String, u32>,
    idf: Vec<f64>,
    /// Precomputed sparse TF-IDF vector per chunk, sorted by term id.
    vectors: Vec<Vec<(u32, f64)>>,
    norms: Vec<f64>,
}

impl Index {
    fn build(chunks: Vec<Chunk>) -> Self {
        let n = chunks.len().max(1) as f64;
        // Intern every token once: a term String is allocated only on its
        // first occurrence in the whole corpus, not per occurrence.
        let mut vocab: FastMap<String, u32> = FastMap::default();
        let mut df: Vec<usize> = Vec::new();
        let mut chunk_ids: Vec<Vec<u32>> = Vec::with_capacity(chunks.len());
        let mut scratch: Vec<u32> = Vec::new();
        for c in &chunks {
            let mut ids: Vec<u32> = Vec::new();
            scan_tokens(&c.text, &mut |t| {
                let id = match vocab.get(t) {
                    Some(&id) => id,
                    None => {
                        let id = vocab.len() as u32;
                        vocab.insert(t.to_string(), id);
                        df.push(0);
                        id
                    }
                };
                ids.push(id);
            });
            scratch.clear();
            scratch.extend_from_slice(&ids);
            scratch.sort_unstable();
            scratch.dedup();
            for &id in &scratch {
                df[id as usize] += 1;
            }
            chunk_ids.push(ids);
        }
        // Remap ids to alphabetical term order (see `term_ids`).
        let mut terms: Vec<(String, u32)> = vocab.into_iter().collect();
        terms.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut remap = vec![0u32; terms.len()];
        let mut term_ids: FastMap<String, u32> = FastMap::default();
        term_ids.reserve(terms.len());
        let mut idf = vec![0.0f64; terms.len()];
        for (new_id, (term, old_id)) in terms.into_iter().enumerate() {
            remap[old_id as usize] = new_id as u32;
            idf[new_id] = ((n + 1.0) / (df[old_id as usize] as f64 + 1.0)).ln() + 1.0;
            term_ids.insert(term, new_id as u32);
        }
        // Sparse vectors + norms, computed once here instead of being
        // rebuilt (with a String per distinct term) on every search.
        let mut vectors = Vec::with_capacity(chunks.len());
        let mut norms = Vec::with_capacity(chunks.len());
        for mut ids in chunk_ids {
            let len = ids.len().max(1) as f64;
            for id in &mut ids {
                *id = remap[*id as usize];
            }
            ids.sort_unstable();
            let mut vec: Vec<(u32, f64)> = Vec::new();
            let mut i = 0;
            while i < ids.len() {
                let id = ids[i];
                let mut count = 1usize;
                while i + count < ids.len() && ids[i + count] == id {
                    count += 1;
                }
                vec.push((id, (count as f64 / len) * idf[id as usize]));
                i += count;
            }
            norms.push(vec.iter().map(|(_, v)| v * v).sum::<f64>().sqrt());
            vectors.push(vec);
        }
        Self {
            chunks,
            term_ids,
            idf,
            vectors,
            norms,
        }
    }

    fn vectorise(&self, terms: &[String]) -> Vec<(u32, f64)> {
        let len = terms.len().max(1) as f64;
        let mut ids: Vec<u32> = terms
            .iter()
            .filter_map(|t| self.term_ids.get(t).copied())
            .collect();
        ids.sort_unstable();
        let mut vec = Vec::new();
        let mut i = 0;
        while i < ids.len() {
            let id = ids[i];
            let mut count = 1usize;
            while i + count < ids.len() && ids[i + count] == id {
                count += 1;
            }
            vec.push((id, (count as f64 / len) * self.idf[id as usize]));
            i += count;
        }
        vec
    }

    fn search(&self, query: &str, k: usize) -> Vec<Hit> {
        let qv = self.vectorise(&tokenize(query));
        let qnorm = qv.iter().map(|(_, v)| v * v).sum::<f64>().sqrt();
        if qnorm == 0.0 {
            return Vec::new();
        }
        // Score by index first; clone only the top-k chunks, not every
        // chunk with a positive score.
        let mut scored: Vec<(f64, usize)> = Vec::new();
        for (ci, cv) in self.vectors.iter().enumerate() {
            let cnorm = self.norms[ci];
            if cnorm == 0.0 {
                continue;
            }
            let dot: f64 = qv
                .iter()
                .map(|(t, v)| {
                    v * cv
                        .binary_search_by_key(t, |(id, _)| *id)
                        .map(|pos| cv[pos].1)
                        .unwrap_or(0.0)
                })
                .sum();
            let score = dot / (qnorm * cnorm);
            if score > 0.0 {
                scored.push((score, ci));
            }
        }
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        scored.truncate(k);
        scored
            .into_iter()
            .map(|(score, ci)| Hit {
                chunk: self.chunks[ci].clone(),
                score,
            })
            .collect()
    }
}

/// Extractive answer: best sentence (by query-term coverage) from top hits.
fn extractive_answer(query: &str, hits: &[Hit]) -> Option<(String, String)> {
    let mut q = tokenize(query);
    q.sort_unstable();
    q.dedup();
    let mut best: Option<(usize, String, String)> = None;
    let mut seen: Vec<&str> = Vec::new();
    for hit in hits {
        for sent in sentences(&hit.chunk.text) {
            seen.clear();
            scan_tokens(sent, &mut |t| {
                // `t` borrows the scanner buffer, so keep the query's own
                // copy of a matched term in `seen`.
                if let Ok(pos) = q.binary_search_by(|probe| probe.as_str().cmp(t)) {
                    let term = q[pos].as_str();
                    if !seen.contains(&term) {
                        seen.push(term);
                    }
                }
            });
            let overlap = seen.len();
            if overlap > 0 && best.as_ref().map_or(true, |(b, _, _)| overlap > *b) {
                best = Some((
                    overlap,
                    sent.to_string(),
                    format!("[{}:{}]", hit.chunk.doc, hit.chunk.index),
                ));
            }
        }
    }
    best.map(|(_, s, cite)| (s, cite))
}

fn sample_docs() -> Vec<(String, String)> {
    vec![
        ("rag.md".into(), "Retrieval augmented generation grounds a language model in external documents. A retriever first searches an index for relevant chunks, then those chunks are placed in the prompt as context. This reduces hallucination because the model can cite retrieved evidence instead of relying only on memory.".into()),
        ("chunking.md".into(), "Chunking splits long documents into smaller passages before indexing. Small chunks give precise retrieval but may lose surrounding context. Large chunks keep context but dilute the signal with unrelated text. Overlapping chunks preserve sentences that cross a boundary.".into()),
        ("tfidf.md".into(), "TF-IDF scores a term by how often it appears in a chunk and how rare it is across the whole corpus. Common words receive low weight, while distinctive words receive high weight. Cosine similarity then compares a query vector with each chunk vector to rank results.".into()),
        ("cooking.md".into(), "A good tomato sauce needs ripe tomatoes, olive oil, garlic and patience. Simmer gently so the flavours concentrate without burning. Fresh basil belongs at the end, not the beginning.".into()),
    ]
}

fn load_dir(dir: &Path) -> Vec<(String, String)> {
    let mut paths: Vec<PathBuf> = Vec::new();
    collect(dir, &mut paths);
    paths.sort();
    paths
        .iter()
        .filter_map(|p| {
            fs::read_to_string(p).ok().map(|t| {
                (
                    p.file_name().unwrap_or_default().to_string_lossy().into_owned(),
                    t,
                )
            })
        })
        .collect()
}

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                collect(&p, out);
            } else if matches!(
                p.extension().and_then(|s| s.to_str()),
                Some("txt") | Some("md")
            ) {
                out.push(p);
            }
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("Usage: rag-doc-qa [docs-dir] <query words...>\nNo dir -> built-in sample docs. No query -> demo query.");
        return;
    }
    // First arg is a directory only if it exists as one; else it's query text.
    let (docs, query) = if !args.is_empty() && Path::new(&args[0]).is_dir() {
        let d = load_dir(Path::new(&args[0]));
        let q = if args.len() > 1 {
            args[1..].join(" ")
        } else {
            "how does retrieval reduce hallucination?".into()
        };
        (if d.is_empty() { sample_docs() } else { d }, q)
    } else if args.is_empty() {
        (
            sample_docs(),
            "how does chunking affect retrieval context?".into(),
        )
    } else {
        (sample_docs(), args.join(" "))
    };

    let chunks: Vec<Chunk> = docs
        .iter()
        .flat_map(|(name, text)| chunk_text(name, text, 45))
        .collect();
    println!(
        "Indexed {} doc(s), {} chunk(s). Query: {query}",
        docs.len(),
        chunks.len()
    );
    let index = Index::build(chunks);
    let hits = index.search(&query, 3);
    if hits.is_empty() {
        println!("No matching chunks. Try different keywords.");
        return;
    }
    for (i, h) in hits.iter().enumerate() {
        println!(
            "\n{}. [{:.3}] [{}:{}] {}",
            i + 1,
            h.score,
            h.chunk.doc,
            h.chunk.index,
            h.chunk.text
        );
    }
    if let Some((answer, cite)) = extractive_answer(&query, &hits) {
        println!("\nAnswer (extractive): {answer} {cite}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenize_drops_stopwords_and_stems() {
        assert_eq!(tokenize("What is chunking?"), vec!["chunk"]);
        assert!(tokenize("the and of").is_empty());
    }

    #[test]
    fn chunking_respects_word_budget() {
        let text = "One two three four five. Six seven eight nine ten. Eleven twelve.";
        let chunks = chunk_text("d.md", text, 6);
        assert!(chunks.len() >= 2);
        assert!(chunks
            .iter()
            .all(|c| c.text.split_whitespace().count() <= 6));
        assert_eq!(chunks[0].index, 0);
    }

    #[test]
    fn relevant_chunk_ranks_first_with_citation() {
        let docs = sample_docs();
        let chunks: Vec<Chunk> = docs
            .iter()
            .flat_map(|(n, t)| chunk_text(n, t, 45))
            .collect();
        let idx = Index::build(chunks);
        let hits = idx.search("tomato sauce basil simmer", 3);
        assert_eq!(&*hits[0].chunk.doc, "cooking.md");
        let (ans, cite) = extractive_answer("tomato sauce basil", &hits).unwrap();
        assert!(ans.to_lowercase().contains("tomato") || ans.contains("basil"));
        assert!(cite.starts_with("[cooking.md:"));
    }
}
