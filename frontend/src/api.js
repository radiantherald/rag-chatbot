const TOKEN_KEY = 'bbps_auth_token';
const USER_KEY = 'bbps_auth_user';

export function getStoredSession() {
  return {
    token: localStorage.getItem(TOKEN_KEY) || '',
    username: localStorage.getItem(USER_KEY) || '',
  };
}

export function setStoredSession(token, username) {
  localStorage.setItem(TOKEN_KEY, token);
  localStorage.setItem(USER_KEY, username);
}

export function clearStoredSession() {
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(USER_KEY);
}

async function apiFetch(path, options = {}) {
  const { token } = getStoredSession();
  const headers = { ...(options.headers || {}) };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  if (!(options.body instanceof FormData) && !headers['Content-Type']) {
    headers['Content-Type'] = 'application/json';
  }
  const resp = await fetch(path, { ...options, headers });
  const isJson = (resp.headers.get('content-type') || '').includes('application/json');
  const data = isJson ? await resp.json() : await resp.text();
  if (!resp.ok) {
    const msg = (data && data.detail) ? data.detail : (typeof data === 'string' ? data : 'Request failed');
    const err = new Error(msg);
    err.status = resp.status;
    throw err;
  }
  return data;
}

export const api = {
  login: (username, password) =>
    apiFetch('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    }),
  register: (username, password) =>
    apiFetch('/api/auth/register', {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    }),
  me: () => apiFetch('/api/auth/me'),
  listLibraries: () => apiFetch('/api/libraries'),
  getLibrary: (kbName) => apiFetch(`/api/libraries/${encodeURIComponent(kbName)}`),
  uploadToLibrary: (kbName, files) => {
    const form = new FormData();
    for (const f of files) {
      form.append('files', f);
    }
    return apiFetch(`/api/libraries/${encodeURIComponent(kbName)}/upload`, {
      method: 'POST',
      body: form,
    });
  },
  deleteLibrary: (kbName) =>
    apiFetch(`/api/libraries/${encodeURIComponent(kbName)}`, { method: 'DELETE' }),
  listChats: (kbName) =>
    apiFetch(`/api/libraries/${encodeURIComponent(kbName)}/chats`),
  getChat: (kbName, chatId) =>
    apiFetch(`/api/libraries/${encodeURIComponent(kbName)}/chats/${encodeURIComponent(chatId)}`),
  deleteChat: (kbName, chatId) =>
    apiFetch(`/api/libraries/${encodeURIComponent(kbName)}/chats/${encodeURIComponent(chatId)}`, {
      method: 'DELETE',
    }),
  clearCacheEntry: (kbName, cacheKey) =>
    apiFetch(`/api/cache/${encodeURIComponent(kbName)}/${encodeURIComponent(cacheKey)}`, {
      method: 'DELETE',
    }),
  streamChat: async (payload, onStatus, onHeartbeat) => {
    const { token } = getStoredSession();
    const resp = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      throw new Error(`Chat request failed (${resp.status})`);
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let finalResult = null;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split('\n\n');
      buffer = parts.pop() || '';
      for (const chunk of parts) {
        const line = chunk.trim();
        if (!line.startsWith('data: ')) continue;
        const evt = JSON.parse(line.slice(6));
        if (evt.type === 'status' && onStatus) {
          onStatus(evt.message);
        } else if (evt.type === 'heartbeat' && onHeartbeat) {
          onHeartbeat(evt.elapsed);
        } else if (evt.type === 'result') {
          finalResult = evt.data;
        } else if (evt.type === 'error') {
          throw new Error(evt.detail || 'Error running pipeline');
        }
      }
    }
    if (!finalResult) {
      throw new Error('Stream ended before receiving a final answer.');
    }
    return finalResult;
  },
};
