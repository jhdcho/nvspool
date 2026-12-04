"""Opt-in BYO Web Search & "Few Fat Turns" research pipeline (100% Python stdlib).

Strictly OFF by default: zero outbound network calls happen unless the user explicitly configures
a search provider via environment variables (`NVSPOOL_WEB_PROVIDER`, `NVSPOOL_WEB_API_KEY`,
`NVSPOOL_SEARXNG_URL`) or `$NVSPOOL_HOME/web.toml` (created via `POST /v1/web/config` with `0o600`
permissions) AND passes `"web": true` on a chat request.

Supported providers:
  - `brave`   : Brave Search API (BYO key)
  - `tavily`  : Tavily Search API (BYO key)
  - `exa`     : Exa Search API (BYO key)
  - `searxng` : User's own / self-hosted SearXNG JSON endpoint
  - `open`    : Public no-key Wikipedia + arXiv APIs (explicit opt-in)

Three-stage "Few Fat Turns" pipeline tuned for SSD-streaming MoE inference:
  1. Plan       : 1 short LLM call (thinking off) -> 2-4 search queries in JSON.
  2. Gather     : parallel search + parallel page fetch + local BM25 rerank (0 LLM calls).
  3. Synthesize : 1 layer-major LLM call -> streamed answer with inline [1][2] citations.

Privacy invariant: attached `<file ...>...</file>` blocks are stripped before planning/searching
so local files never leave the Mac.
"""

from __future__ import annotations

import concurrent.futures
import ipaddress
import json
import math
import os
import re
import socket
import tomllib
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from nvspool.files import extract_readable_html
from nvspool.profile import home

USER_AGENT = "NVSpool/0.1 (+https://github.com/jhdcho/nvspool)"
PROVIDERS = ("brave", "tavily", "exa", "searxng", "open")
KEY_PROVIDERS = frozenset({"brave", "tavily", "exa"})

_URL_RE = re.compile(r"https?://[^\s<>)\"']+")
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_FILE_BLOCK_RE = re.compile(r"<file\b[^>]*>.*?</file>", re.DOTALL | re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were",
    "what", "when", "where", "which", "who", "why", "will", "with",
})

PLANNER_SYSTEM = (
    "You are a concise web research planner. Given the user's question, return ONLY a JSON object "
    'with key "queries": a list of 2 to 4 short, specific web search queries (3-8 words each) '
    "that together gather all facts needed to answer accurately. Do not include private personal details "
    "or file contents in queries. Output valid JSON only, with no markdown fences or explanation."
)

GAP_CHECK_SYSTEM = (
    "You are reviewing gathered web evidence for a user's question. If the evidence is already enough "
    'to write a thorough cited answer, return {"done": true, "queries": []}. Otherwise return '
    '{"done": false, "queries": ["query 1", "query 2"]} with at most 2 targeted follow-up queries '
    "for missing facts. Output valid JSON only."
)

SYNTHESIS_SYSTEM = (
    "You are a local research assistant. Answer the user's question clearly and accurately "
    "using the numbered web evidence below. Cite sources inline as [1], [2], etc. right after claims "
    "they support. If sources disagree or information is missing, say so plainly instead of guessing. "
    "Do not invent citations or URLs."
)

HttpGetFn = Callable[[str, dict[str, str], float], bytes]
HttpPostFn = Callable[[str, bytes, dict[str, str], float], bytes]
FetchUrlFn = Callable[[str, float], tuple[str, str]]
LLMCompleteFn = Callable[..., dict[str, Any]]
StatusEmitFn = Callable[[dict[str, Any]], None]


@dataclass
class WebConfig:
    provider: str = ""
    api_key: str = ""
    searxng_url: str = ""
    source: str = "none"          # "env" | "file" | "none"

    @property
    def configured(self) -> bool:
        if self.provider not in PROVIDERS:
            return False
        if self.provider in KEY_PROVIDERS:
            return bool(self.api_key)
        if self.provider == "searxng":
            return bool(self.searxng_url)
        return self.provider == "open"


@dataclass
class ResearchOptions:
    mode: str = "quick"           # "quick" | "deep"
    max_queries: int = 3
    max_pages: int = 5
    max_passages: int = 10
    evidence_token_budget: int = 2000
    fetch_timeout_s: float = 3.5
    search_timeout_s: float = 5.0
    max_hops: int = 1

    @classmethod
    def for_mode(cls, mode: str | None) -> "ResearchOptions":
        if str(mode or "").lower() == "deep":
            return cls(
                mode="deep",
                max_queries=5,
                max_pages=10,
                max_passages=22,
                evidence_token_budget=6000,
                max_hops=2,
            )
        return cls(mode="quick")


@dataclass
class SearchHit:
    title: str
    url: str
    snippet: str = ""
    source: str = ""
    raw_content: str = ""


@dataclass
class Passage:
    url: str
    title: str
    domain: str
    text: str
    score: float = 0.0
    citation_num: int = 0


@dataclass
class SourceCitation:
    num: int
    title: str
    url: str
    domain: str
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "num": self.num,
            "title": self.title,
            "url": self.url,
            "domain": self.domain,
            "snippet": self.snippet,
        }


@dataclass
class WebResearchResult:
    content: str
    reasoning: str = ""
    finish_reason: str = "stop"
    queries: list[str] = field(default_factory=list)
    sources: list[SourceCitation] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)


def config_path() -> Path:
    return home() / "web.toml"


def _read_file_config() -> WebConfig:
    p = config_path()
    if not p.is_file():
        return WebConfig()
    try:
        data = tomllib.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return WebConfig()
    prov = str(data.get("provider") or "").strip().lower()
    if prov not in PROVIDERS:
        return WebConfig()
    return WebConfig(
        provider=prov,
        api_key=str(data.get("api_key") or "").strip(),
        searxng_url=str(data.get("searxng_url") or "").strip(),
        source="file",
    )


def load_config() -> WebConfig:
    """Load web search config from env vars or `$NVSPOOL_HOME/web.toml`. Off by default."""
    env_prov = os.environ.get("NVSPOOL_WEB_PROVIDER", "").strip().lower()
    if env_prov:
        if env_prov not in PROVIDERS:
            return WebConfig()
        return WebConfig(
            provider=env_prov,
            api_key=os.environ.get("NVSPOOL_WEB_API_KEY", "").strip(),
            searxng_url=os.environ.get("NVSPOOL_SEARXNG_URL", "").strip(),
            source="env",
        )
    return _read_file_config()


def _validate_http_url(url: str, label: str = "URL") -> str:
    clean = str(url or "").strip()
    parsed = urllib.parse.urlparse(clean)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"{label} must be a valid http(s) URL")
    return clean


def _toml_str(s: str) -> str:
    return json.dumps(str(s), ensure_ascii=False)


def save_config(provider: str | None, api_key: str | None = None, searxng_url: str | None = None) -> WebConfig:
    """Save (or clear) local `$NVSPOOL_HOME/web.toml` with strict `0o600` permissions."""
    prov = str(provider or "").strip().lower()
    p = config_path()
    if not prov or prov in ("none", "off", "disabled"):
        if p.exists():
            p.unlink()
        return load_config()
    if prov not in PROVIDERS:
        raise ValueError(f"unsupported provider {prov!r}; choose one of {', '.join(PROVIDERS)}")

    existing = _read_file_config()
    key = str(api_key or "").strip()
    if not key and existing.provider == prov and existing.api_key:
        key = existing.api_key
    s_url = str(searxng_url or "").strip()
    if not s_url and existing.provider == prov and existing.searxng_url:
        s_url = existing.searxng_url

    if prov in KEY_PROVIDERS and not key:
        raise ValueError(f"{prov} requires an API key")
    if prov == "searxng":
        s_url = _validate_http_url(s_url, "searxng_url")

    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"provider = {_toml_str(prov)}"]
    if prov in KEY_PROVIDERS:
        lines.append(f"api_key = {_toml_str(key)}")
    if prov == "searxng":
        lines.append(f"searxng_url = {_toml_str(s_url)}")
    body = ("\n".join(lines) + "\n").encode("utf-8")

    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, body)
    finally:
        os.close(fd)
    os.chmod(tmp, 0o600)
    os.replace(tmp, p)
    return load_config()


def public_config(cfg: WebConfig | None = None) -> dict[str, Any]:
    """Safe view of web search config for UI/API responses — never exposes the raw API key."""
    c = cfg if cfg is not None else load_config()
    return {
        "configured": c.configured,
        "provider": c.provider if c.configured else "",
        "has_api_key": bool(c.api_key),
        "searxng_url": c.searxng_url if c.provider == "searxng" else "",
        "source": c.source if c.configured else "none",
        "providers": list(PROVIDERS),
    }


def domain_of(url: str) -> str:
    host = urllib.parse.urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def _is_public_url(url: str) -> bool:
    """Reject non-http(s) URLs and loopback/private/link-local hosts when fetching web pages."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname.strip().lower()
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        return False
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_global
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except OSError:
        return False
    for info in infos:
        addr = info[4][0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            return False
        if not ip.is_global:
            return False
    return bool(infos)


def default_http_get(url: str, headers: dict[str, str], timeout: float) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **headers}, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def default_http_post(url: str, body: bytes, headers: dict[str, str], timeout: float) -> bytes:
    req = urllib.request.Request(
        url,
        data=body,
        headers={"User-Agent": USER_AGENT, "Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def default_fetch_url(url: str, timeout: float, max_bytes: int = 512_000) -> tuple[str, str]:
    """Fetch a public web page directly from the user's Mac and return (content_type, text)."""
    if not _is_public_url(url):
        raise ValueError(f"blocked non-public URL: {url!r}")
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        final_url = resp.geturl()
        if final_url and final_url != url and not _is_public_url(final_url):
            raise ValueError("blocked redirect to non-public URL")
        ctype = str(resp.headers.get("Content-Type") or "text/html").lower()
        data = resp.read(max_bytes)
        charset = resp.headers.get_content_charset() or "utf-8"
        return ctype, data.decode(charset, errors="replace")


def _strip_tags_quick(s: str) -> str:
    out: list[str] = []
    in_tag = False
    for ch in s:
        if ch == "<":
            in_tag = True
        elif ch == ">":
            in_tag = False
        elif not in_tag:
            out.append(ch)
    return " ".join("".join(out).split())


def _search_wikipedia(query: str, limit: int, timeout: float, http_get: HttpGetFn) -> list[SearchHit]:
    qs = urllib.parse.urlencode({
        "action": "query", "list": "search", "srsearch": query,
        "srlimit": str(limit), "format": "json", "utf8": "1",
    })
    url = f"https://en.wikipedia.org/w/api.php?{qs}"
    data = json.loads(http_get(url, {"Accept": "application/json"}, timeout).decode("utf-8", "replace"))
    hits: list[SearchHit] = []
    for item in data.get("query", {}).get("search", []):
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        page_url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
        hits.append(SearchHit(
            title=title, url=page_url,
            snippet=_strip_tags_quick(str(item.get("snippet") or "")), source="wikipedia",
        ))
    return hits


def _search_arxiv(query: str, limit: int, timeout: float, http_get: HttpGetFn) -> list[SearchHit]:
    qs = urllib.parse.urlencode({"search_query": f"all:{query}", "start": "0", "max_results": str(limit)})
    raw = http_get(f"https://export.arxiv.org/api/query?{qs}", {"Accept": "application/atom+xml"}, timeout)
    root = ET.fromstring(raw)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    hits: list[SearchHit] = []
    for entry in root.findall("atom:entry", ns):
        title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
        summary = " ".join((entry.findtext("atom:summary", "", ns) or "").split())
        link = (entry.findtext("atom:id", "", ns) or "").strip()
        if not title or not link:
            continue
        hits.append(SearchHit(
            title=title, url=link, snippet=summary[:300], source="arxiv",
            raw_content=f"{title}\n\nAbstract: {summary}",
        ))
    return hits


def _search_brave(query: str, limit: int, api_key: str, timeout: float, http_get: HttpGetFn) -> list[SearchHit]:
    if not api_key:
        raise ValueError("Brave Search requires an API key.")
    qs = urllib.parse.urlencode({"q": query, "count": str(limit)})
    url = f"https://api.search.brave.com/res/v1/web/search?{qs}"
    raw = http_get(url, {"Accept": "application/json", "X-Subscription-Token": api_key}, timeout)
    data = json.loads(raw.decode("utf-8", "replace"))
    hits: list[SearchHit] = []
    for item in data.get("web", {}).get("results", []):
        u = str(item.get("url") or "").strip()
        if not u:
            continue
        hits.append(SearchHit(
            title=str(item.get("title") or u).strip(), url=u,
            snippet=str(item.get("description") or "").strip(), source="brave",
        ))
    return hits


def _search_tavily(query: str, limit: int, api_key: str, timeout: float, http_post: HttpPostFn) -> list[SearchHit]:
    if not api_key:
        raise ValueError("Tavily Search requires an API key.")
    payload = json.dumps({
        "api_key": api_key, "query": query, "max_results": limit,
        "search_depth": "basic", "include_raw_content": False,
    }).encode("utf-8")
    raw = http_post("https://api.tavily.com/search", payload, {"Accept": "application/json"}, timeout)
    data = json.loads(raw.decode("utf-8", "replace"))
    hits: list[SearchHit] = []
    for item in data.get("results", []):
        u = str(item.get("url") or "").strip()
        if not u:
            continue
        content = str(item.get("content") or "").strip()
        hits.append(SearchHit(
            title=str(item.get("title") or u).strip(), url=u,
            snippet=content[:300], source="tavily",
            raw_content=content if len(content) > 250 else "",
        ))
    return hits


def _search_exa(query: str, limit: int, api_key: str, timeout: float, http_post: HttpPostFn) -> list[SearchHit]:
    if not api_key:
        raise ValueError("Exa Search requires an API key.")
    payload = json.dumps({
        "query": query, "numResults": limit, "contents": {"text": {"maxCharacters": 2000}},
    }).encode("utf-8")
    raw = http_post("https://api.exa.ai/search", payload, {"Accept": "application/json", "x-api-key": api_key}, timeout)
    data = json.loads(raw.decode("utf-8", "replace"))
    hits: list[SearchHit] = []
    for item in data.get("results", []):
        u = str(item.get("url") or "").strip()
        if not u:
            continue
        text = str(item.get("text") or "").strip()
        hits.append(SearchHit(
            title=str(item.get("title") or u).strip(), url=u,
            snippet=text[:300], source="exa", raw_content=text,
        ))
    return hits


def _search_searxng(query: str, limit: int, base_url: str, timeout: float, http_get: HttpGetFn) -> list[SearchHit]:
    endpoint = _validate_http_url(base_url, "searxng_url").rstrip("/")
    if not endpoint.endswith("/search"):
        endpoint += "/search"
    qs = urllib.parse.urlencode({"q": query, "format": "json"})
    raw = http_get(f"{endpoint}?{qs}", {"Accept": "application/json"}, timeout)
    data = json.loads(raw.decode("utf-8", "replace"))
    hits: list[SearchHit] = []
    for item in data.get("results", [])[:limit]:
        u = str(item.get("url") or "").strip()
        if not u:
            continue
        hits.append(SearchHit(
            title=str(item.get("title") or u).strip(), url=u,
            snippet=str(item.get("content") or "").strip(), source="searxng",
        ))
    return hits


def search_query(
    query: str,
    config: WebConfig,
    *,
    limit: int = 5,
    timeout: float = 5.0,
    http_get: HttpGetFn | None = None,
    http_post: HttpPostFn | None = None,
) -> list[SearchHit]:
    """Execute one search query via the user's configured provider."""
    if not config.configured:
        raise ValueError("web search is not configured; set NVSPOOL_WEB_PROVIDER or configure it in Web Setup")
    get_fn = http_get or default_http_get
    post_fn = http_post or default_http_post
    p = config.provider
    if p == "brave":
        return _search_brave(query, limit, config.api_key, timeout, get_fn)
    if p == "tavily":
        return _search_tavily(query, limit, config.api_key, timeout, post_fn)
    if p == "exa":
        return _search_exa(query, limit, config.api_key, timeout, post_fn)
    if p == "searxng":
        return _search_searxng(query, limit, config.searxng_url, timeout, get_fn)
    hits: list[SearchHit] = []
    for fn, n in ((_search_wikipedia, max(2, limit - 2)), (_search_arxiv, 2)):
        try:
            hits.extend(fn(query, n, timeout, get_fn))
        except Exception:
            continue
    return hits


def fetch_pages(
    hits: list[SearchHit],
    *,
    timeout: float = 3.5,
    max_workers: int = 6,
    fetch_url: FetchUrlFn | None = None,
) -> list[tuple[SearchHit, str]]:
    """Fetch and clean search hit pages concurrently; fall back to snippets on error."""
    fetch_fn = fetch_url or default_fetch_url
    results: list[tuple[SearchHit, str]] = []

    def _one(hit: SearchHit) -> tuple[SearchHit, str]:
        if hit.raw_content.strip():
            return hit, hit.raw_content.strip()
        try:
            ctype, body = fetch_fn(hit.url, timeout)
            if "html" in ctype or "<html" in body[:500].lower() or "<body" in body[:2000].lower():
                page_title, clean = extract_readable_html(body)
                if page_title and (not hit.title or hit.title == hit.url):
                    hit = SearchHit(title=page_title, url=hit.url, snippet=hit.snippet, source=hit.source)
                if len(clean) >= 80:
                    return hit, clean
            elif "text/plain" in ctype or "markdown" in ctype:
                clean = body.strip()
                if clean:
                    return hit, clean
        except Exception:
            pass
        return hit, hit.snippet.strip()

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(hits)))) as pool:
        futs = [pool.submit(_one, h) for h in hits]
        for fut in concurrent.futures.as_completed(futs):
            hit, text = fut.result()
            if text:
                results.append((hit, text))
    return results


def _tokenize(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall(text.lower()) if len(w) > 1 and w not in _STOPWORDS]


def chunk_document(hit: SearchHit, text: str, *, max_chars: int = 1000, overlap_chars: int = 120) -> list[Passage]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []
    dom = domain_of(hit.url)
    chunks: list[str] = []
    cur = ""
    for para in paragraphs:
        if len(para) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            start = 0
            while start < len(para):
                end = min(len(para), start + max_chars)
                chunks.append(para[start:end].strip())
                if end == len(para):
                    break
                start = max(start + 1, end - overlap_chars)
            continue
        if cur and len(cur) + 2 + len(para) > max_chars:
            chunks.append(cur)
            cur = para
        else:
            cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        chunks.append(cur)
    return [Passage(url=hit.url, title=hit.title or dom, domain=dom, text=c) for c in chunks]


def select_passages(
    queries: list[str],
    docs: list[tuple[SearchHit, str]],
    *,
    max_passages: int = 10,
    token_budget: int = 2000,
    max_per_url: int = 3,
) -> list[Passage]:
    """Rank fetched passages locally with BM25 and enforce source diversity & token budget."""
    passages: list[Passage] = []
    for hit, text in docs:
        passages.extend(chunk_document(hit, text))
    if not passages:
        return []

    q_terms: list[str] = []
    for q in queries:
        q_terms.extend(_tokenize(q))
    q_counts = Counter(q_terms)
    if not q_counts:
        return passages[:max_passages]

    doc_tokens = [_tokenize(f"{p.title} {p.text}") for p in passages]
    n_docs = len(doc_tokens)
    avgdl = sum(len(t) for t in doc_tokens) / max(1, n_docs)
    df: Counter[str] = Counter()
    for toks in doc_tokens:
        for term in set(toks):
            df[term] += 1

    k1, b = 1.5, 0.75
    for p, toks in zip(passages, doc_tokens):
        tf = Counter(toks)
        dl = len(toks) or 1
        score = 0.0
        for term, q_weight in q_counts.items():
            f = tf.get(term, 0)
            if f == 0:
                continue
            n_q = df.get(term, 0)
            idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
            denom = f + k1 * (1.0 - b + b * dl / max(1.0, avgdl))
            score += min(q_weight, 2) * idf * (f * (k1 + 1.0)) / denom
        p.score = score

    ranked = sorted(passages, key=lambda p: p.score, reverse=True)
    selected: list[Passage] = []
    per_url: Counter[str] = Counter()
    used_tokens = 0
    for p in ranked:
        if len(selected) >= max_passages:
            break
        if per_url[p.url] >= max_per_url:
            continue
        est_tokens = max(1, len(p.text) // 4)
        if selected and used_tokens + est_tokens > token_budget:
            continue
        selected.append(p)
        per_url[p.url] += 1
        used_tokens += est_tokens
    return selected


def extract_urls(text: str) -> list[str]:
    seen: list[str] = []
    for m in _URL_RE.findall(text):
        u = m.rstrip(".,;:!?")
        if u not in seen:
            seen.append(u)
    return seen


def user_question_without_files(messages: list[dict[str, Any]]) -> str:
    """Return the latest user question with `<file ...>...</file>` blocks stripped.

    Guarantees attached local files are NEVER leaked into web search planning or external queries.
    """
    for m in reversed(messages):
        if m.get("role") == "user":
            raw = m.get("content")
            if isinstance(raw, list):
                text = "".join(str(p.get("text") or "") for p in raw if isinstance(p, dict))
            else:
                text = str(raw or "")
            return _FILE_BLOCK_RE.sub("", text).strip()
    return ""


def parse_queries_json(raw: str, fallback_question: str, max_queries: int) -> list[str]:
    cleaned = raw.strip()
    for close in ("</think>", "<channel|>", "<|end_message|>"):
        if close in cleaned:
            cleaned = cleaned.split(close, 1)[1].strip()
    candidates: list[str] = []
    match = _JSON_OBJ_RE.search(cleaned)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("queries"), list):
                candidates = [str(q).strip() for q in obj["queries"] if str(q).strip()]
        except json.JSONDecodeError:
            pass
    if not candidates:
        for line in cleaned.splitlines():
            s = line.strip().lstrip("-*•0123456789.) ").strip("\"' ")
            if 4 <= len(s) <= 120 and not s.startswith("{"):
                candidates.append(s)
    out: list[str] = []
    seen_lower: set[str] = set()
    for q in candidates:
        key = q.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            out.append(q)
        if len(out) >= max_queries:
            break
    if not out:
        short = " ".join(fallback_question.split())[:120].strip()
        if short:
            out = [short]
    return out


def parse_gap_check(raw: str, max_queries: int = 2) -> tuple[bool, list[str]]:
    cleaned = raw.strip()
    for close in ("</think>", "<channel|>", "<|end_message|>"):
        if close in cleaned:
            cleaned = cleaned.split(close, 1)[1].strip()
    match = _JSON_OBJ_RE.search(cleaned)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                done = bool(obj.get("done", True))
                qs = [str(q).strip() for q in (obj.get("queries") or []) if str(q).strip()][:max_queries]
                return (done or not qs), qs
        except json.JSONDecodeError:
            pass
    return True, []


def _build_sources_and_context(passages: list[Passage]) -> tuple[list[SourceCitation], str]:
    url_to_num: dict[str, int] = {}
    sources: list[SourceCitation] = []
    blocks: list[str] = []
    for p in passages:
        num = url_to_num.get(p.url)
        if num is None:
            num = len(sources) + 1
            url_to_num[p.url] = num
            sources.append(SourceCitation(
                num=num, title=p.title, url=p.url, domain=p.domain,
                snippet=p.text[:240].replace("\n", " ").strip(),
            ))
        p.citation_num = num
        blocks.append(f"[{num}] {p.title} ({p.domain})\n{p.text}")
    return sources, "\n\n---\n\n".join(blocks)


class WebResearchPipeline:
    """Three-stage Few-Fat-Turns web research pipeline over any `complete(...)` callable."""

    def __init__(
        self,
        complete_fn: LLMCompleteFn,
        *,
        http_get: HttpGetFn | None = None,
        http_post: HttpPostFn | None = None,
        fetch_url: FetchUrlFn | None = None,
    ):
        self.complete_fn = complete_fn
        self.http_get = http_get
        self.http_post = http_post
        self.fetch_url = fetch_url

    def _run_searches(self, queries: list[str], config: WebConfig, opts: ResearchOptions) -> list[SearchHit]:
        hits: list[SearchHit] = []
        seen_urls: set[str] = set()
        per_query = max(3, opts.max_pages // max(1, len(queries)) + 2)

        def _one(q: str) -> list[SearchHit]:
            return search_query(
                q, config, limit=per_query, timeout=opts.search_timeout_s,
                http_get=self.http_get, http_post=self.http_post,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, max(1, len(queries)))) as pool:
            futs = [pool.submit(_one, q) for q in queries]
            for fut in concurrent.futures.as_completed(futs):
                for h in fut.result():
                    if h.url and h.url not in seen_urls:
                        seen_urls.add(h.url)
                        hits.append(h)
        return hits[: opts.max_pages]

    def run(
        self,
        messages: list[dict[str, Any]],
        config: WebConfig,
        *,
        mode: str = "quick",
        strategy: str | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        stop_strings: list[str] | None = None,
        on_text: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
        on_status: StatusEmitFn | None = None,
        on_sources: Callable[[list[dict[str, Any]]], None] | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> WebResearchResult:
        if not config.configured:
            raise ValueError("web search is not configured; set NVSPOOL_WEB_PROVIDER or configure it in Web Setup")
        cancelled = stop or (lambda: False)
        opts = ResearchOptions.for_mode(mode)
        emit_status = on_status or (lambda _d: None)

        question = user_question_without_files(messages)
        if not question:
            raise ValueError("web search requires a text question (attached local files are never sent to search providers)")

        direct_urls = extract_urls(question)
        all_queries: list[str] = []
        all_docs: list[tuple[SearchHit, str]] = []
        seen_urls: set[str] = set()

        # Stage 1: Plan queries (short LLM call, thinking off)
        emit_status({"stage": "planning", "detail": "Planning search queries…"})
        plan_res = self.complete_fn(
            [
                {"role": "system", "content": PLANNER_SYSTEM},
                {"role": "user", "content": f"Question: {question}"},
            ],
            strategy=strategy, max_tokens=120, temperature=0.0, thinking=False, stop=cancelled,
        )
        if cancelled():
            return WebResearchResult(content="", finish_reason="stop")

        queries = parse_queries_json(str(plan_res.get("content") or ""), question, opts.max_queries)
        all_queries.extend(queries)
        emit_status({"stage": "queries", "detail": f"Planned {len(all_queries)} queries", "queries": list(all_queries)})

        # Stage 2: Parallel search + parallel page fetch (+ optional gap-check hop in deep mode)
        follow_up: list[str] = []
        for hop in range(opts.max_hops):
            if cancelled():
                return WebResearchResult(content="", finish_reason="stop")
            if hop > 0 and not follow_up:
                break
            hop_queries = queries if hop == 0 else follow_up
            emit_status({
                "stage": "searching",
                "detail": f"Searching ({config.provider}) for {len(hop_queries)} queries…",
                "queries": list(all_queries),
            })
            hits = self._run_searches(hop_queries, config, opts)
            if hop == 0:
                for u in direct_urls:
                    if u not in {h.url for h in hits}:
                        hits.insert(0, SearchHit(title=domain_of(u), url=u, snippet="", source="direct"))

            fresh_hits = [h for h in hits if h.url not in seen_urls]
            for h in fresh_hits:
                seen_urls.add(h.url)

            if fresh_hits:
                emit_status({
                    "stage": "reading",
                    "detail": f"Reading {len(fresh_hits)} source{'s' if len(fresh_hits) != 1 else ''}…",
                })
                all_docs.extend(fetch_pages(fresh_hits, timeout=opts.fetch_timeout_s, fetch_url=self.fetch_url))

            if hop + 1 < opts.max_hops and all_docs and not cancelled():
                emit_status({"stage": "planning", "detail": "Checking evidence for gaps…"})
                preview = select_passages([question, *all_queries], all_docs, max_passages=6, token_budget=1200)
                _, preview_text = _build_sources_and_context(preview)
                gap_res = self.complete_fn(
                    [
                        {"role": "system", "content": GAP_CHECK_SYSTEM},
                        {"role": "user", "content": f"Question: {question}\n\nEvidence so far:\n{preview_text}"},
                    ],
                    strategy=strategy, max_tokens=96, temperature=0.0, thinking=False, stop=cancelled,
                )
                done, follow_up = parse_gap_check(str(gap_res.get("content") or ""), max_queries=2)
                if done or not follow_up:
                    break
                all_queries.extend(follow_up)

        if cancelled():
            return WebResearchResult(content="", finish_reason="stop")

        # Local BM25 rerank & citation assignment
        passages = select_passages(
            [question, *all_queries], all_docs,
            max_passages=opts.max_passages, token_budget=opts.evidence_token_budget,
        )
        sources, evidence_block = _build_sources_and_context(passages)
        if on_sources is not None:
            on_sources([s.to_dict() for s in sources])

        # Stage 3: Single fat synthesis call
        emit_status({
            "stage": "synthesizing",
            "detail": (
                f"Synthesizing from {len(passages)} passage{'s' if len(passages) != 1 else ''} "
                f"across {len(sources)} source{'s' if len(sources) != 1 else ''}…"
            ),
        })
        synth_messages: list[dict[str, Any]] = [{"role": "system", "content": SYNTHESIS_SYSTEM}]
        for m in messages[:-1]:
            if m.get("role") != "system":
                synth_messages.append({"role": m.get("role", "user"), "content": m.get("content", "")})
        last_user = str(messages[-1].get("content") or question)
        if evidence_block:
            user_with_evidence = (
                f"{last_user}\n\n"
                f"<web_evidence>\n{evidence_block}\n</web_evidence>\n\n"
                "Answer the request above using the evidence, citing sources inline like [1]."
            )
        else:
            user_with_evidence = (
                f"{last_user}\n\n"
                "Note: web search returned no readable sources. Answer carefully and clearly note that "
                "live web sources could not be retrieved."
            )
        synth_messages.append({"role": "user", "content": user_with_evidence})

        synth = self.complete_fn(
            synth_messages,
            strategy=strategy,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            stop_strings=stop_strings,
            on_text=on_text,
            on_reasoning=on_reasoning,
            stop=cancelled,
        )
        return WebResearchResult(
            content=str(synth.get("content") or ""),
            reasoning=str(synth.get("reasoning") or ""),
            finish_reason=str(synth.get("finish_reason") or "stop"),
            queries=all_queries,
            sources=sources,
            usage=dict(synth.get("usage") or {}),
            stats=dict(synth.get("stats") or {}),
        )
