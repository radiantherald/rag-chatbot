import React, { useEffect, useMemo, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import 'katex/dist/katex.min.css';
import {
  BookOpen,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  ExternalLink,
  Eye,
  EyeOff,
  FileText,
  FileUp,
  FolderOpen,
  Landmark,
  Loader2,
  LogOut,
  Menu,
  MessageSquare,
  Plus,
  Search,
  Send,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { api, clearStoredSession, getStoredSession, setStoredSession } from './api.js';

const STARTER_PROMPTS = [
  {
    label: '⚖️ Compare two circulars',
    prompt: 'Compare the latest circular against the older circular and list all changes with citations.',
  },
  {
    label: '🏢 Check team applicability',
    prompt: 'Which teams, operating units, or billers are required to act on these circulars?',
  },
  {
    label: '🕰️ Check active vs superseded',
    prompt: 'Which circulars in the library are currently Active vs Superseded or Amended?',
  },
  {
    label: '📋 Summarize compliance deadlines',
    prompt: 'Summarize key mandatory compliance requirements and effective dates across active circulars.',
  },
];

function StatusBadge({ status }) {
  const s = (status || 'Active').toLowerCase();
  const cls =
    s === 'superseded' ? 'badge badge-superseded' : s === 'amended' ? 'badge badge-amended' : 'badge badge-active';
  const dot = s === 'superseded' ? '●' : s === 'amended' ? '●' : '●';
  return (
    <span className={cls}>
      {dot} {status || 'Active'}
    </span>
  );
}

function Expander({ title, defaultOpen = false, children }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="expander">
      <button type="button" className="expander-header" onClick={() => setOpen(!open)}>
        <span>{title}</span>
        {open ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
      </button>
      {open && <div className="expander-body">{children}</div>}
    </div>
  );
}

function CopyButton({ text }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    const clean = (text || '').trim();
    try {
      await navigator.clipboard.writeText(clean);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = clean;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
    }
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <button
      type="button"
      className="btn btn-pill"
      onClick={handleCopy}
      style={copied ? { color: '#34d399', borderColor: 'rgba(52,211,153,0.45)' } : undefined}
    >
      {copied ? <Check size={13} /> : <Copy size={13} />}
      {copied ? 'Copied' : 'Copy'}
    </button>
  );
}

function AuthScreen({ onAuthenticated }) {
  const [tab, setTab] = useState('login');
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPass, setConfirmPass] = useState('');
  const [showPass, setShowPass] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');

  const handleLogin = async (e) => {
    e.preventDefault();
    setError('');
    setSuccess('');
    setLoading(true);
    try {
      const res = await api.login(username.trim(), password);
      setStoredSession(res.token, res.username);
      onAuthenticated(res.username);
    } catch (err) {
      setError(err.message || 'Invalid username or password');
    } finally {
      setLoading(false);
    }
  };

  const handleRegister = async (e) => {
    e.preventDefault();
    setError('');
    setSuccess('');
    if (password !== confirmPass) {
      setError('Passwords do not match');
      return;
    }
    if (password.length < 6) {
      setError('Password must be at least 6 characters');
      return;
    }
    setLoading(true);
    try {
      const res = await api.register(username.trim(), password);
      setSuccess(`${res.message} You can now sign in.`);
      setTab('login');
      setConfirmPass('');
    } catch (err) {
      setError(err.message || 'Could not create account');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-page">
      <div className="auth-container">
        <div className="gemini-hero" style={{ paddingTop: '1rem', paddingBottom: '1.25rem' }}>
          <h1>BBPS Compliance</h1>
          <p>Sign in to analyze circulars, track supersessions, and compare compliance rules.</p>
        </div>

        <div className="tabs">
          <button
            type="button"
            className={`tab-btn ${tab === 'login' ? 'active' : ''}`}
            onClick={() => {
              setTab('login');
              setError('');
            }}
          >
            Sign In
          </button>
          <button
            type="button"
            className={`tab-btn ${tab === 'register' ? 'active' : ''}`}
            onClick={() => {
              setTab('register');
              setError('');
            }}
          >
            Create Account
          </button>
        </div>

        <form className="glass-card" onSubmit={tab === 'login' ? handleLogin : handleRegister}>
          {error && <div className="alert alert-error">{error}</div>}
          {success && <div className="alert alert-success">{success}</div>}

          <div style={{ marginBottom: '0.9rem' }}>
            <label className="field-label">Username</label>
            <input
              className="input"
              type="text"
              placeholder={tab === 'login' ? 'Enter your username' : 'Choose a username'}
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              required
            />
          </div>

          <div style={{ marginBottom: tab === 'register' ? '0.9rem' : '1.15rem' }}>
            <label className="field-label">Password</label>
            <div style={{ position: 'relative' }}>
              <input
                className="input"
                type={showPass ? 'text' : 'password'}
                placeholder={tab === 'login' ? 'Enter your password' : 'Minimum 6 characters'}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                style={{ paddingRight: '2.5rem' }}
                required
              />
              <button
                type="button"
                onClick={() => setShowPass(!showPass)}
                style={{
                  position: 'absolute',
                  right: '0.65rem',
                  top: '50%',
                  transform: 'translateY(-50%)',
                  background: 'transparent',
                  border: 'none',
                  color: '#9ca3af',
                  cursor: 'pointer',
                  padding: '2px',
                  display: 'flex',
                }}
                aria-label="Toggle password visibility"
              >
                {showPass ? <EyeOff size={16} /> : <Eye size={16} />}
              </button>
            </div>
          </div>

          {tab === 'register' && (
            <div style={{ marginBottom: '1.15rem' }}>
              <label className="field-label">Confirm Password</label>
              <input
                className="input"
                type={showPass ? 'text' : 'password'}
                placeholder="Re-enter password"
                value={confirmPass}
                onChange={(e) => setConfirmPass(e.target.value)}
                required
              />
            </div>
          )}

          <button type="submit" className="btn btn-primary" disabled={loading}>
            {loading ? 'Please wait...' : tab === 'login' ? 'Sign In' : 'Create Account'}
          </button>
        </form>
      </div>
    </div>
  );
}

function DocumentsExplorerView({ username, initialKb, onLogout }) {
  const [libraries, setLibraries] = useState([]);
  const [kbName, setKbName] = useState(initialKb || 'vision_kb');
  const [sources, setSources] = useState([]);
  const [loading, setLoading] = useState(true);
  const [query, setQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState('All');
  const [expandedDoc, setExpandedDoc] = useState(null);
  const [docPages, setDocPages] = useState({});
  const [loadingPages, setLoadingPages] = useState('');

  useEffect(() => {
    api
      .listLibraries()
      .then((res) => {
        const libs = res.libraries || [];
        setLibraries(libs);
        if (libs.length > 0 && !libs.includes(kbName)) {
          setKbName(libs[0]);
        }
      })
      .catch(() => setLibraries([]));
  }, []);

  useEffect(() => {
    if (!kbName) return;
    setLoading(true);
    setExpandedDoc(null);
    const url = new URL(window.location.href);
    url.searchParams.set('kb', kbName);
    window.history.replaceState({}, '', url.toString());
    api
      .getLibrary(kbName)
      .then((res) => setSources(res.sources || []))
      .catch(() => setSources([]))
      .finally(() => setLoading(false));
  }, [kbName]);

  const stats = useMemo(() => {
    let totalPages = 0;
    let totalChars = 0;
    let activeCount = 0;
    let supersededCount = 0;
    for (const s of sources) {
      totalPages += Number(s.total_pages || 0);
      totalChars += Number(s.total_chars || 0);
      if ((s.status || 'Active').toLowerCase().includes('supersed')) {
        supersededCount += 1;
      } else {
        activeCount += 1;
      }
    }
    return {
      totalDocs: sources.length,
      totalPages,
      totalChars,
      estTokens: Math.round(totalChars / 4),
      activeCount,
      supersededCount,
    };
  }, [sources]);

  const filteredSources = useMemo(() => {
    const q = query.trim().toLowerCase();
    return sources.filter((s) => {
      const st = (s.status || 'Active').toLowerCase();
      if (statusFilter === 'Active' && st !== 'active') return false;
      if (statusFilter === 'Superseded' && !st.includes('supersed')) return false;
      if (statusFilter === 'Amended' && !st.includes('amend')) return false;
      if (!q) return true;
      const hay = [
        s.source,
        s.circular_ref,
        s.circular_date,
        s.subject,
        s.addressed_to,
        s.superseded_by,
        ...(s.applicable_entities || []),
        ...(s.applicable_internal_teams || []),
        ...(s.headings_preview || []),
      ]
        .filter(Boolean)
        .join(' ')
        .toLowerCase();
      return hay.includes(q);
    });
  }, [sources, query, statusFilter]);

  const togglePagesPreview = async (srcName) => {
    if (expandedDoc === srcName) {
      setExpandedDoc(null);
      return;
    }
    setExpandedDoc(srcName);
    if (docPages[srcName]) return;
    setLoadingPages(srcName);
    try {
      const res = await api.getDocumentDetail(kbName, srcName);
      setDocPages((prev) => ({ ...prev, [srcName]: res.pages || [] }));
    } catch {
      setDocPages((prev) => ({ ...prev, [srcName]: [] }));
    } finally {
      setLoadingPages('');
    }
  };

  return (
    <div className="explorer-page">
      <div className="explorer-container">
        <div className="explorer-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.8rem' }}>
            <Landmark size={24} color="#60a5fa" />
            <div>
              <h1 style={{ margin: 0, fontSize: '1.35rem', fontWeight: 600 }}>
                Stored Circulars Explorer
              </h1>
              <div style={{ fontSize: '0.82rem', color: '#9ca3af', marginTop: '2px' }}>
                Library: <strong style={{ color: '#e5e7eb' }}>{kbName}</strong> · Signed in as{' '}
                <strong style={{ color: '#e5e7eb' }}>{username}</strong>
              </div>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', flexWrap: 'wrap' }}>
            {libraries.length > 1 && (
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                <span style={{ fontSize: '0.8rem', color: '#9ca3af' }}>Switch Library:</span>
                {libraries.map((lib) => (
                  <button
                    key={lib}
                    type="button"
                    className={`docs-pill-btn${lib === kbName ? ' open' : ''}`}
                    onClick={() => setKbName(lib)}
                  >
                    {lib}
                  </button>
                ))}
              </div>
            )}
            <a href="/" className="docs-pill-btn" style={{ textDecoration: 'none' }}>
              ← Open Chat
            </a>
            <button type="button" className="docs-pill-btn" onClick={onLogout}>
              <LogOut size={13} /> Logout
            </button>
          </div>
        </div>

        <div className="explorer-stats-grid">
          <div className="explorer-stat-card">
            <div className="explorer-stat-label">Total Circulars</div>
            <div className="explorer-stat-value">{stats.totalDocs}</div>
          </div>
          <div className="explorer-stat-card">
            <div className="explorer-stat-label">Active / Superseded</div>
            <div className="explorer-stat-value">
              <span style={{ color: '#6ee7b7' }}>{stats.activeCount}</span>
              <span style={{ color: '#64748b', fontSize: '1rem' }}> / </span>
              <span style={{ color: '#fca5a5' }}>{stats.supersededCount}</span>
            </div>
          </div>
          <div className="explorer-stat-card">
            <div className="explorer-stat-label">Total Pages</div>
            <div className="explorer-stat-value">{stats.totalPages.toLocaleString()}</div>
          </div>
          <div className="explorer-stat-card">
            <div className="explorer-stat-label">Library Context Size</div>
            <div className="explorer-stat-value">
              {(stats.totalChars / 1000).toFixed(1)}k chars{' '}
              <span style={{ fontSize: '0.82rem', color: '#9ca3af', fontWeight: 400 }}>
                (~{stats.estTokens.toLocaleString()} tok)
              </span>
            </div>
          </div>
        </div>

        <div className="explorer-toolbar">
          <div style={{ position: 'relative', flex: '1 1 320px', maxWidth: '480px' }}>
            <Search
              size={15}
              color="#9ca3af"
              style={{ position: 'absolute', left: '0.8rem', top: '50%', transform: 'translateY(-50%)' }}
            />
            <input
              className="input"
              style={{ paddingLeft: '2.25rem' }}
              placeholder="Search filename, circular ref, subject, addressee, or team..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', flexWrap: 'wrap' }}>
            {['All', 'Active', 'Superseded', 'Amended'].map((st) => (
              <button
                key={st}
                type="button"
                className={`docs-pill-btn${statusFilter === st ? ' open' : ''}`}
                onClick={() => setStatusFilter(st)}
              >
                {st}
              </button>
            ))}
          </div>
        </div>

        {loading ? (
          <div className="glass-card" style={{ color: '#9ca3af', textAlign: 'center', padding: '2.5rem' }}>
            Loading stored circulars...
          </div>
        ) : filteredSources.length === 0 ? (
          <div className="glass-card" style={{ color: '#9ca3af', textAlign: 'center', padding: '2.5rem' }}>
            No circulars match the current filter.
          </div>
        ) : (
          <div className="explorer-doc-grid">
            {filteredSources.map((s) => {
              const isOpen = expandedDoc === s.source;
              const pages = docPages[s.source] || [];
              return (
                <div key={s.source} className="explorer-doc-card">
                  <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: '1rem', flexWrap: 'wrap' }}>
                    <div style={{ flex: 1, minWidth: '240px' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', flexWrap: 'wrap' }}>
                        <FileText size={17} color="#60a5fa" />
                        <strong style={{ fontSize: '0.98rem', color: '#f8fafc', wordBreak: 'break-word' }}>
                          {s.source}
                        </strong>
                        <StatusBadge status={s.status} />
                      </div>
                      <div style={{ fontSize: '0.8rem', color: '#94a3b8', marginTop: '0.3rem', display: 'flex', flexWrap: 'wrap', gap: '0.75rem' }}>
                        {s.circular_ref && <span>Ref: <strong style={{ color: '#cbd5e1' }}>{s.circular_ref}</strong></span>}
                        {s.circular_date && <span>Date: <strong style={{ color: '#cbd5e1' }}>{s.circular_date}</strong></span>}
                        {s.effective_date && <span>Effective: <strong style={{ color: '#cbd5e1' }}>{s.effective_date}</strong></span>}
                        <span>Pages: <strong style={{ color: '#cbd5e1' }}>{s.total_pages}</strong></span>
                        <span>Size: <strong style={{ color: '#cbd5e1' }}>{(s.total_chars || 0).toLocaleString()} chars</strong></span>
                      </div>
                    </div>

                    <button
                      type="button"
                      className={`docs-pill-btn${isOpen ? ' open' : ''}`}
                      onClick={() => togglePagesPreview(s.source)}
                    >
                      <BookOpen size={13} color="#60a5fa" />
                      <span>{isOpen ? 'Hide Extracted Pages' : 'View Extracted Pages'}</span>
                    </button>
                  </div>

                  {(s.subject || s.addressed_to) && (
                    <div style={{ marginTop: '0.7rem', fontSize: '0.84rem', lineHeight: 1.5, color: '#d1d5db' }}>
                      {s.subject && (
                        <div>
                          <span style={{ color: '#94a3b8' }}>Subject: </span>
                          {s.subject}
                        </div>
                      )}
                      {s.addressed_to && (
                        <div style={{ marginTop: '2px' }}>
                          <span style={{ color: '#94a3b8' }}>Addressed To: </span>
                          {s.addressed_to}
                        </div>
                      )}
                    </div>
                  )}

                  {(s.superseded_by || s.supersedes_sources?.length > 0 || s.referenced_circulars?.length > 0) && (
                    <div style={{ marginTop: '0.55rem', fontSize: '0.78rem', color: '#fbbf24', display: 'flex', flexDirection: 'column', gap: '2px' }}>
                      {s.superseded_by && <div>⚠️ Superseded by: <strong>{s.superseded_by}</strong></div>}
                      {s.supersedes_sources?.length > 0 && (
                        <div style={{ color: '#93c5fd' }}>Supersedes: {s.supersedes_sources.join(', ')}</div>
                      )}
                      {s.referenced_circulars?.length > 0 && (
                        <div style={{ color: '#94a3b8' }}>
                          Referenced Circulars: {s.referenced_circulars.slice(0, 6).join(', ')}
                        </div>
                      )}
                    </div>
                  )}

                  {(s.applicable_entities?.length > 0 || s.applicable_internal_teams?.length > 0) && (
                    <div style={{ marginTop: '0.65rem', display: 'flex', flexWrap: 'wrap', gap: '0.35rem' }}>
                      {(s.applicable_entities || []).map((ent) => (
                        <span key={`ent-${ent}`} className="explorer-tag">
                          {ent}
                        </span>
                      ))}
                      {(s.applicable_internal_teams || []).map((tm) => (
                        <span
                          key={`tm-${tm}`}
                          className="explorer-tag"
                          style={{ background: 'rgba(148, 163, 184, 0.12)', borderColor: 'rgba(148, 163, 184, 0.25)', color: '#cbd5e1' }}
                        >
                          {tm}
                        </span>
                      ))}
                    </div>
                  )}

                  {!isOpen && s.headings_preview?.length > 0 && (
                    <div style={{ marginTop: '0.55rem', fontSize: '0.76rem', color: '#94a3b8' }}>
                      Sections: {s.headings_preview.join(' · ')}
                    </div>
                  )}

                  {isOpen && (
                    <div className="explorer-pages-box">
                      {loadingPages === s.source ? (
                        <div style={{ color: '#93c5fd', fontSize: '0.84rem', display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
                          <Loader2 size={14} className="spin" /> Loading extracted pages...
                        </div>
                      ) : pages.length === 0 ? (
                        <div style={{ color: '#9ca3af', fontSize: '0.82rem' }}>No page text found.</div>
                      ) : (
                        pages.map((pg) => (
                          <div
                            key={pg.label}
                            style={{
                              paddingBottom: '0.75rem',
                              marginBottom: '0.75rem',
                              borderBottom: '1px solid rgba(255,255,255,0.06)',
                            }}
                          >
                            <div style={{ fontSize: '0.78rem', fontWeight: 600, color: '#93c5fd', marginBottom: '0.3rem' }}>
                              {pg.label} ({(pg.char_count || 0).toLocaleString()} chars)
                            </div>
                            <pre
                              style={{
                                margin: 0,
                                whiteSpace: 'pre-wrap',
                                wordBreak: 'break-word',
                                fontFamily: 'inherit',
                                fontSize: '0.81rem',
                                lineHeight: 1.55,
                                color: '#d1d5db',
                              }}
                            >
                              {pg.content}
                            </pre>
                          </div>
                        ))
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}

export default function App() {
  const [username, setUsername] = useState(() => getStoredSession().username || '');
  const [checkingAuth, setCheckingAuth] = useState(true);
  const [sidebarOpen, setSidebarOpen] = useState(true);

  const [libraries, setLibraries] = useState([]);
  const [selectedLib, setSelectedLib] = useState('');
  const [creatingNewLib, setCreatingNewLib] = useState(false);
  const [newLibName, setNewLibName] = useState('new_library');
  const [libMenuOpen, setLibMenuOpen] = useState(false);
  const [sources, setSources] = useState([]);
  const [loadingLib, setLoadingLib] = useState(false);

  const [queuedFiles, setQueuedFiles] = useState([]);
  const [isDragging, setIsDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadNotice, setUploadNotice] = useState('');

  const [messages, setMessages] = useState([]);
  const [recentChats, setRecentChats] = useState([]);
  const [chatSearch, setChatSearch] = useState('');
  const [activeChatId, setActiveChatId] = useState(null);
  const [docsOpen, setDocsOpen] = useState(false);
  const [docsFilter, setDocsFilter] = useState('');
  const [inputText, setInputText] = useState('');
  const [sending, setSending] = useState(false);
  const [statusLine, setStatusLine] = useState('');
  const [elapsedSec, setElapsedSec] = useState(0);
  const [chatError, setChatError] = useState('');

  const chatEndRef = useRef(null);
  const fileInputRef = useRef(null);
  const libMenuRef = useRef(null);
  const docsMenuRef = useRef(null);

  useEffect(() => {
    const handleOutside = (e) => {
      if (libMenuRef.current && !libMenuRef.current.contains(e.target)) {
        setLibMenuOpen(false);
      }
      if (docsMenuRef.current && !docsMenuRef.current.contains(e.target)) {
        setDocsOpen(false);
      }
    };
    document.addEventListener('mousedown', handleOutside);
    return () => document.removeEventListener('mousedown', handleOutside);
  }, []);

  const activeKbName = useMemo(() => {
    const raw = creatingNewLib ? newLibName : selectedLib;
    return (raw || 'vision_kb').trim().replace(/[^a-zA-Z0-9_-]/g, '_') || 'vision_kb';
  }, [creatingNewLib, newLibName, selectedLib]);

  // Verify stored token on boot
  useEffect(() => {
    const sess = getStoredSession();
    if (!sess.token) {
      setUsername('');
      setCheckingAuth(false);
      return;
    }
    api
      .me()
      .then((res) => setUsername(res.username))
      .catch(() => {
        clearStoredSession();
        setUsername('');
      })
      .finally(() => setCheckingAuth(false));
  }, []);

  // Load accessible libraries for signed-in user
  const refreshLibraries = async (preferredKb) => {
    try {
      const res = await api.listLibraries();
      const libs = res.libraries || [];
      setLibraries(libs);
      if (libs.length > 0) {
        const target =
          preferredKb && libs.includes(preferredKb)
            ? preferredKb
            : libs.includes('vision_kb')
            ? 'vision_kb'
            : libs[0];
        setCreatingNewLib(false);
        setSelectedLib(target);
      } else {
        setCreatingNewLib(true);
        setNewLibName('vision_kb');
      }
    } catch (err) {
      console.error('Failed to list libraries:', err);
    }
  };

  useEffect(() => {
    if (username) {
      refreshLibraries();
    }
  }, [username]);

  const refreshChats = async (kbName, q = chatSearch) => {
    if (!username || !kbName || creatingNewLib) {
      setRecentChats([]);
      return;
    }
    try {
      const res = await api.listChats(kbName, q);
      setRecentChats(res.chats || []);
    } catch {
      setRecentChats([]);
    }
  };

  // Load selected library details and recent chats (only after libraries list resolves)
  useEffect(() => {
    if (!username || creatingNewLib || !selectedLib) {
      if (creatingNewLib) {
        setSources([]);
        setRecentChats([]);
      }
      return;
    }
    if (libraries.length > 0 && !libraries.includes(selectedLib)) {
      return;
    }
    let cancelled = false;
    setMessages([]);
    setActiveChatId(null);
    setChatSearch('');
    setChatError('');
    setLoadingLib(true);
    api
      .getLibrary(selectedLib)
      .then((res) => {
        if (!cancelled) setSources(res.sources || []);
      })
      .catch(() => {
        if (!cancelled) setSources([]);
      })
      .finally(() => {
        if (!cancelled) setLoadingLib(false);
      });
    api
      .listChats(selectedLib, '')
      .then((res) => {
        if (!cancelled) setRecentChats(res.chats || []);
      })
      .catch(() => {
        if (!cancelled) setRecentChats([]);
      });
    return () => {
      cancelled = true;
    };
  }, [username, selectedLib, creatingNewLib, libraries]);

  useEffect(() => {
    if (!username || creatingNewLib || !selectedLib || !libraries.includes(selectedLib)) return;
    let cancelled = false;
    const t = setTimeout(() => {
      api
        .listChats(selectedLib, chatSearch)
        .then((res) => {
          if (!cancelled) setRecentChats(res.chats || []);
        })
        .catch(() => {
          if (!cancelled) setRecentChats([]);
        });
    }, 180);
    return () => {
      cancelled = true;
      clearTimeout(t);
    };
  }, [username, selectedLib, creatingNewLib, chatSearch, libraries]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, sending]);

  // @mention autocomplete
  const mentionQuery = useMemo(() => {
    const match = inputText.match(/(?:^|\s)@([^\s]*)$/);
    return match ? match[1].toLowerCase() : null;
  }, [inputText]);

  const mentionSuggestions = useMemo(() => {
    if (mentionQuery === null) return [];
    return sources
      .filter(
        (s) =>
          s.source.toLowerCase().includes(mentionQuery) ||
          (s.circular_ref || '').toLowerCase().includes(mentionQuery),
      )
      .slice(0, 6);
  }, [mentionQuery, sources]);

  const insertMention = (srcName) => {
    setInputText((prev) => prev.replace(/(^|\s)@[^\s]*$/, `$1@${srcName} `));
  };

  const handleLogout = () => {
    clearStoredSession();
    setUsername('');
    setLibraries([]);
    setSources([]);
    setMessages([]);
  };

  const handleUpload = async () => {
    if (!queuedFiles.length) return;
    setUploading(true);
    setUploadNotice('');
    setChatError('');
    try {
      const res = await api.uploadToLibrary(activeKbName, queuedFiles);
      setQueuedFiles([]);
      if (fileInputRef.current) fileInputRef.current.value = '';
      setUploadNotice(
        `Indexed ${res.processed_files.length} file(s) into "${res.kb_name}" in ${res.processing_time_seconds}s.`,
      );
      await refreshLibraries(res.kb_name);
      setSources(res.sources || []);
    } catch (err) {
      setChatError(err.message || 'Upload failed');
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteLibrary = async () => {
    if (!libraries.includes(activeKbName)) return;
    try {
      await api.deleteLibrary(activeKbName);
      setSources([]);
      setUploadNotice(`Deleted library: ${activeKbName}`);
      await refreshLibraries();
    } catch (err) {
      setChatError(err.message || 'Delete failed');
    }
  };

  const sendMessage = async (overrideText) => {
    const prompt = (overrideText ?? inputText).trim();
    if (!prompt || sending) return;
    setChatError('');
    if (!overrideText) setInputText('');

    const userMsg = { role: 'user', content: prompt };
    const nextHistory = [...messages, userMsg];
    setMessages(nextHistory);

    if (sources.length === 0) {
      setMessages([
        ...nextHistory,
        {
          role: 'assistant',
          content: 'Please upload and process circulars in the left panel first.',
        },
      ]);
      return;
    }

    setSending(true);
    setElapsedSec(0);
    setStatusLine('Assembling context...');
    try {
      const historyPayload = messages.map((m) => ({ role: m.role, content: m.content }));
      const res = await api.streamChat(
        {
          kb_name: activeKbName,
          message: prompt,
          history: historyPayload,
          chat_id: activeChatId,
        },
        (msg) => setStatusLine(msg),
        (sec) => setElapsedSec(sec),
      );
      if (res) {
        if (res.chat_id) {
          setActiveChatId(res.chat_id);
        }
        setMessages([
          ...nextHistory,
          {
            role: 'assistant',
            content: res.answer,
            thought_trace: res.thought_trace,
            agent_trace: res.agent_trace,
            citations: res.citations,
            referenced_images: res.referenced_images,
            execution_time_seconds: res.execution_time_seconds,
          },
        ]);
        refreshChats(activeKbName, chatSearch);
      }
    } catch (err) {
      setMessages([
        ...nextHistory,
        { role: 'assistant', content: `Error: ${err.message || 'Failed to generate response'}` },
      ]);
    } finally {
      setSending(false);
      setStatusLine('');
      setElapsedSec(0);
    }
  };

  const handleSelectChat = async (chatId) => {
    if (sending || chatId === activeChatId) return;
    setChatError('');
    try {
      const res = await api.getChat(activeKbName, chatId);
      const chat = res.chat;
      if (chat) {
        setActiveChatId(chat.id);
        setMessages(chat.messages || []);
      }
    } catch (err) {
      setChatError(err.message || 'Failed to load chat');
    }
  };

  const handleDeleteChat = async (e, chatId) => {
    e.stopPropagation();
    try {
      await api.deleteChat(activeKbName, chatId);
      setRecentChats((prev) => prev.filter((c) => c.id !== chatId));
      if (activeChatId === chatId) {
        setActiveChatId(null);
        setMessages([]);
      }
    } catch {
      /* ignore */
    }
  };

  if (checkingAuth) {
    return (
      <div className="auth-page">
        <div style={{ color: '#9ca3af' }}>Loading BBPS Compliance...</div>
      </div>
    );
  }

  if (!username) {
    return <AuthScreen onAuthenticated={(u) => setUsername(u)} />;
  }

  const urlParams = new URLSearchParams(window.location.search);
  if (urlParams.get('view') === 'documents') {
    return (
      <DocumentsExplorerView
        username={username}
        initialKb={urlParams.get('kb') || selectedLib}
        onLogout={handleLogout}
      />
    );
  }

  const popoverFilteredSources = docsFilter.trim()
    ? sources.filter(
        (s) =>
          s.source.toLowerCase().includes(docsFilter.trim().toLowerCase()) ||
          (s.circular_ref || '').toLowerCase().includes(docsFilter.trim().toLowerCase()) ||
          (s.subject || '').toLowerCase().includes(docsFilter.trim().toLowerCase()),
      )
    : sources;

  return (
    <div className="app-shell">
      {/* Sidebar */}
      <aside className={`sidebar ${sidebarOpen ? '' : 'collapsed'}`}>
        <div className="sidebar-inner">
        <div className="sidebar-brand">
          <h2>
            <Landmark size={19} color="#60a5fa" /> BBPS Compliance
          </h2>
        </div>

        <button
          type="button"
          className="btn btn-primary"
          onClick={() => {
            setMessages([]);
            setActiveChatId(null);
            setChatError('');
          }}
        >
          <Plus size={16} /> New Chat
        </button>

        <div className="divider" />

        <div className="section-title" style={{ justifyContent: 'space-between' }}>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.45rem' }}>
            <FolderOpen size={16} color="#93c5fd" /> Circular Library
          </span>
          {libraries.includes(activeKbName) && (
            <button
              type="button"
              className="recent-chat-del"
              style={{ opacity: 0.75 }}
              onClick={handleDeleteLibrary}
              title={`Delete library "${activeKbName}"`}
              aria-label={`Delete library ${activeKbName}`}
            >
              <Trash2 size={14} />
            </button>
          )}
        </div>

        {libraries.length > 0 ? (
          <>
            <label className="field-label">Your Libraries ({libraries.length})</label>
            <div className="lib-select-wrap" ref={libMenuRef}>
              <button
                type="button"
                className={`lib-select-trigger${libMenuOpen ? ' open' : ''}`}
                onClick={() => setLibMenuOpen((prev) => !prev)}
                aria-expanded={libMenuOpen}
              >
                <span className="lib-select-label">
                  {creatingNewLib ? 'Create New Library...' : selectedLib}
                </span>
                <ChevronDown
                  size={16}
                  style={{
                    color: '#9ca3af',
                    transform: libMenuOpen ? 'rotate(180deg)' : 'rotate(0deg)',
                    transition: 'transform 0.16s ease',
                  }}
                />
              </button>
              {libMenuOpen && (
                <div className="lib-select-menu" role="listbox">
                  {libraries.map((lib) => {
                    const active = !creatingNewLib && selectedLib === lib;
                    return (
                      <button
                        key={lib}
                        type="button"
                        role="option"
                        aria-selected={active}
                        className={`lib-select-item${active ? ' active' : ''}`}
                        onClick={() => {
                          setCreatingNewLib(false);
                          setSelectedLib(lib);
                          setLibMenuOpen(false);
                        }}
                      >
                        <span>{lib}</span>
                        {active && <Check size={14} color="#60a5fa" />}
                      </button>
                    );
                  })}
                  <div className="lib-select-divider" />
                  <button
                    type="button"
                    role="option"
                    aria-selected={creatingNewLib}
                    className={`lib-select-item${creatingNewLib ? ' active' : ''}`}
                    onClick={() => {
                      setCreatingNewLib(true);
                      setLibMenuOpen(false);
                    }}
                  >
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem', color: '#93c5fd' }}>
                      <Plus size={14} color="#60a5fa" /> Create New Library...
                    </span>
                  </button>
                </div>
              )}
            </div>
            {creatingNewLib && (
              <div style={{ marginBottom: '0.65rem' }}>
                <label className="field-label">New Library Name</label>
                <input
                  className="input"
                  value={newLibName}
                  onChange={(e) => setNewLibName(e.target.value)}
                  placeholder="new_library"
                />
              </div>
            )}
          </>
        ) : (
          <div style={{ marginBottom: '0.65rem' }}>
            <div style={{ fontSize: '0.78rem', color: '#9ca3af', marginBottom: '0.4rem' }}>
              No saved libraries yet — enter a name and upload circulars below.
            </div>
            <label className="field-label">Library Name</label>
            <input
              className="input"
              value={newLibName}
              onChange={(e) => setNewLibName(e.target.value)}
              placeholder="vision_kb"
            />
          </div>
        )}

        <div style={{ marginTop: '0.35rem', marginBottom: '0.65rem' }}>
          <label className="field-label">Upload BBPS Circulars &amp; Documents</label>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".pdf,.docx,.doc,.txt,.csv,.xlsx,.xls,.png,.jpg,.jpeg"
            onChange={(e) => setQueuedFiles(Array.from(e.target.files || []))}
            style={{ display: 'none' }}
          />
          <div
            className={`upload-dropzone ${isDragging ? 'dragging' : ''}`}
            onClick={() => fileInputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              const dropped = Array.from(e.dataTransfer.files || []);
              if (dropped.length) setQueuedFiles(dropped);
            }}
          >
            <FileUp size={18} color="#60a5fa" />
            <div className="upload-dropzone-title">
              Drop circulars here or <span style={{ color: '#93c5fd', textDecoration: 'underline' }}>Browse files</span>
            </div>
            <div className="upload-dropzone-sub">
              PDF, DOCX, TXT, CSV, XLSX, PNG, JPG
            </div>
          </div>

          {queuedFiles.length > 0 && (
            <div className="upload-file-list">
              {queuedFiles.map((f, fIdx) => (
                <div key={`${f.name}-${fIdx}`} className="upload-file-chip">
                  <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{f.name}</span>
                  <button
                    type="button"
                    onClick={() => setQueuedFiles((prev) => prev.filter((_, i) => i !== fIdx))}
                    style={{ background: 'transparent', border: 'none', color: '#9ca3af', cursor: 'pointer', padding: 0 }}
                    aria-label={`Remove ${f.name}`}
                  >
                    ✕
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        {queuedFiles.length > 0 && (
          <button
            type="button"
            className="btn btn-primary"
            disabled={uploading}
            onClick={handleUpload}
            style={{ marginBottom: '0.55rem' }}
          >
            <FileUp size={15} />
            {uploading ? 'Processing with Gemma 4...' : `Process ${queuedFiles.length} File(s)`}
          </button>
        )}

        {uploadNotice && <div className="alert alert-success" style={{ fontSize: '0.78rem' }}>{uploadNotice}</div>}

        {!creatingNewLib && libraries.includes(activeKbName) && (
          <>
            <div className="divider" />
            <div className="section-title" style={{ marginBottom: '0.45rem' }}>
              <MessageSquare size={15} color="#93c5fd" /> Recent Chats ({recentChats.length})
            </div>
            <div style={{ position: 'relative', marginBottom: '0.45rem' }}>
              <Search
                size={13}
                color="#9ca3af"
                style={{ position: 'absolute', left: '0.62rem', top: '50%', transform: 'translateY(-50%)', pointerEvents: 'none' }}
              />
              <input
                className="input"
                style={{ padding: '0.38rem 0.65rem 0.38rem 1.85rem', fontSize: '0.78rem', borderRadius: '10px' }}
                placeholder="Search words in chats..."
                value={chatSearch}
                onChange={(e) => setChatSearch(e.target.value)}
              />
            </div>
            {recentChats.length === 0 ? (
              <div style={{ fontSize: '0.76rem', color: '#9ca3af', padding: '0.25rem 0.2rem' }}>
                {chatSearch.trim()
                  ? `No chats matching "${chatSearch.trim()}"`
                  : 'No recent chats yet.'}
              </div>
            ) : (
              <div className="recent-chats-list">
                {recentChats.map((c) => {
                  const isActive = c.id === activeChatId;
                  return (
                    <div
                      key={c.id}
                      role="button"
                      tabIndex={0}
                      className={`recent-chat-item${isActive ? ' active' : ''}`}
                      onClick={() => handleSelectChat(c.id)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') handleSelectChat(c.id);
                      }}
                      title={c.match_snippet || c.title}
                    >
                      <div style={{ flex: 1, minWidth: 0 }}>
                        <div className="recent-chat-title">{c.title}</div>
                        {c.match_snippet && (
                          <div style={{ fontSize: '0.7rem', color: '#93c5fd', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            {c.match_snippet}
                          </div>
                        )}
                      </div>
                      <button
                        type="button"
                        className="recent-chat-del"
                        onClick={(e) => handleDeleteChat(e, c.id)}
                        aria-label="Delete chat"
                      >
                        <Trash2 size={13} />
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </>
        )}

        </div>
      </aside>

      {/* Main Content */}
      <main className="main-area">
        <div className="topbar">
          <button type="button" className="icon-btn" onClick={() => setSidebarOpen(!sidebarOpen)}>
            <Menu size={16} /> {sidebarOpen ? 'Hide Sidebar' : 'Libraries'}
          </button>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.9rem', fontSize: '0.8rem', color: '#9ca3af' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.55rem', position: 'relative' }} ref={docsMenuRef}>
              <span>
                Library: <strong style={{ color: '#e5e7eb' }}>{activeKbName}</strong>
                {loadingLib ? ' (loading...)' : ''}
              </span>
              {!loadingLib && sources.length > 0 && (
                <button
                  type="button"
                  className={`docs-pill-btn${docsOpen ? ' open' : ''}`}
                  onClick={() => setDocsOpen((prev) => !prev)}
                  aria-expanded={docsOpen}
                >
                  <BookOpen size={13} color="#60a5fa" />
                  <span>{sources.length} document(s)</span>
                  <ChevronDown
                    size={13}
                    style={{
                      transform: docsOpen ? 'rotate(180deg)' : 'rotate(0deg)',
                      transition: 'transform 0.16s ease',
                    }}
                  />
                </button>
              )}
              {docsOpen && sources.length > 0 && (
                <div className="docs-popover">
                  <div className="docs-popover-header">
                    <span>Stored Circulars ({sources.length})</span>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
                      <span style={{ fontSize: '0.72rem', color: '#94a3b8', fontWeight: 400 }}>
                        Click @ to tag
                      </span>
                      <a
                        href={`/?view=documents&kb=${encodeURIComponent(activeKbName)}`}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="docs-tag-btn"
                        style={{ textDecoration: 'none', display: 'inline-flex', alignItems: 'center', gap: '0.28rem' }}
                        title="Open full document explorer in a new tab"
                      >
                        <span>Open in new tab</span>
                        <ExternalLink size={11} />
                      </a>
                    </div>
                  </div>
                  {sources.length > 5 && (
                    <input
                      className="input"
                      style={{ padding: '0.4rem 0.65rem', fontSize: '0.78rem', marginBottom: '0.5rem' }}
                      placeholder="Filter circulars..."
                      value={docsFilter}
                      onChange={(e) => setDocsFilter(e.target.value)}
                    />
                  )}
                  <div className="docs-popover-list">
                    {popoverFilteredSources.map((s) => (
                      <div key={s.source} className="docs-popover-item">
                        <div style={{ flex: 1, minWidth: 0 }}>
                          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.5rem' }}>
                            <strong style={{ color: '#f1f5f9', fontSize: '0.82rem', wordBreak: 'break-word' }}>
                              {s.source}
                            </strong>
                            <StatusBadge status={s.status} />
                          </div>
                          <div style={{ color: '#9ca3af', fontSize: '0.74rem', marginTop: '2px' }}>
                            {[s.circular_ref, s.circular_date, `${s.total_pages}p`].filter(Boolean).join(' | ')}
                          </div>
                        </div>
                        <button
                          type="button"
                          className="docs-tag-btn"
                          title={`Tag @${s.source} in chat`}
                          onClick={() => {
                            setInputText((prev) => `${prev ? prev.trimEnd() + ' ' : ''}@${s.source} `);
                            setDocsOpen(false);
                          }}
                        >
                          @
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
            <span style={{ width: '1px', height: '16px', background: 'rgba(255,255,255,0.12)' }} />
            <span>
              Signed in as <strong style={{ color: '#e5e7eb' }}>{username}</strong>
            </span>
            <button type="button" className="docs-pill-btn" onClick={handleLogout} title="Logout">
              <LogOut size={13} color="#9ca3af" />
              <span>Logout</span>
            </button>
          </div>
        </div>

        <div className="chat-scroll">
          <div className="reading-column">
            {chatError && <div className="alert alert-error">{chatError}</div>}

            {messages.length === 0 && (
              <>
                <div className="gemini-hero">
                  <h1>Hello, {username}</h1>
                  <p>
                    Ask anything about BBPS circulars, compare rules across versions, or check team &amp; biller applicability.
                  </p>
                </div>

                {sources.length > 0 ? (
                  <div className="starter-grid">
                    {STARTER_PROMPTS.map((item) => (
                      <button
                        key={item.label}
                        type="button"
                        className="btn"
                        onClick={() => sendMessage(item.prompt)}
                      >
                        {item.label}
                      </button>
                    ))}
                  </div>
                ) : (
                  <div className="alert alert-info">
                    Upload BBPS circulars in the left panel to get started.
                  </div>
                )}
              </>
            )}

            {messages.map((msg, idx) => (
              <div key={idx} className={`msg-card ${msg.role}`}>
                <div className="msg-role">
                  {msg.role === 'user' ? 'You' : 'BBPS Assistant'}
                  {msg.execution_time_seconds !== undefined && (
                    <span>· {msg.execution_time_seconds}s</span>
                  )}
                </div>

                <div className="markdown-body">
                  <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]}>
                    {msg.content}
                  </ReactMarkdown>
                </div>

                {msg.role === 'assistant' && msg.citations?.length > 0 && (
                  <div style={{ marginTop: '0.75rem' }}>
                    <Expander title={`📚 Sources (${msg.citations.length} circular(s))`}>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.35rem' }}>
                        {msg.citations.map((cit, cIdx) => (
                          <div
                            key={cIdx}
                            style={{
                              display: 'flex',
                              alignItems: 'center',
                              justifyContent: 'space-between',
                              gap: '0.5rem',
                              padding: '0.25rem 0',
                              fontSize: '0.84rem',
                              color: '#e5e7eb',
                            }}
                          >
                            <span style={{ overflowWrap: 'anywhere' }}>{cit.source || cit.circular_ref}</span>
                            <StatusBadge status={cit.status} />
                          </div>
                        ))}
                      </div>
                    </Expander>
                  </div>
                )}

                {msg.referenced_images?.length > 0 && (
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: '0.6rem', marginTop: '0.65rem' }}>
                    {msg.referenced_images.map((src, iIdx) => (
                      <img
                        key={iIdx}
                        src={src}
                        alt={`Ref ${iIdx + 1}`}
                        style={{ width: '100%', borderRadius: '10px', border: '1px solid rgba(255,255,255,0.1)' }}
                      />
                    ))}
                  </div>
                )}

                {msg.role === 'assistant' && (
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginTop: '0.65rem' }}>
                    <CopyButton text={msg.content} />
                  </div>
                )}
              </div>
            ))}

            {sending && (
              <div className="msg-card assistant">
                <div className="msg-role">
                  <Sparkles size={13} color="#60a5fa" /> BBPS Assistant
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: '#93c5fd', fontSize: '0.9rem' }}>
                  <Loader2 size={15} className="spin" />
                  <span>
                    {statusLine || 'Running Context Engineering pipeline...'}
                    {elapsedSec > 0 ? ` (${elapsedSec}s)` : ''}
                  </span>
                </div>
              </div>
            )}

            <div ref={chatEndRef} />
          </div>
        </div>

        {/* Composer with @mention autocomplete */}
        <div className="composer-wrap">
          <div className="composer-box">
            {mentionSuggestions.length > 0 && (
              <div className="mention-menu">
                {mentionSuggestions.map((item) => (
                  <button
                    key={item.source}
                    type="button"
                    className="mention-item"
                    onClick={() => insertMention(item.source)}
                  >
                    <span>@{item.source}</span>
                    <span style={{ fontSize: '0.75rem', color: '#9ca3af' }}>
                      {item.circular_ref || item.status}
                    </span>
                  </button>
                ))}
              </div>
            )}

            <textarea
              className="composer-textarea"
              rows={1}
              placeholder="Ask about BBPS circulars, type @ to tag a circular, or check team applicability..."
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  sendMessage();
                }
              }}
            />

            <button
              type="button"
              className="btn btn-primary"
              style={{ width: 'auto', minHeight: '2.2rem', padding: '0.4rem 0.85rem' }}
              disabled={sending || !inputText.trim()}
              onClick={() => sendMessage()}
            >
              <Send size={15} />
            </button>
          </div>
        </div>
      </main>
    </div>
  );
}
