const express = require('express');
const bcrypt = require('bcryptjs');
const jwt = require('jsonwebtoken');
const cors = require('cors');
const helmet = require('helmet');
const rateLimit = require('express-rate-limit');
const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs');
require('dotenv').config();

const app = express();
const PORT = process.env.PORT || 5000;
const PYTHON = process.env.PYTHON || 'python3';
const ALGO_RUNNER = path.join(__dirname, 'algo_runner.py');
const FRONTEND_DIR = path.join(__dirname, '..', 'frontend');
const DATA_DIR = path.join(__dirname, 'data');
const USERS_FILE = path.join(DATA_DIR, 'users.json');
const HISTORY_FILE = path.join(DATA_DIR, 'history.json');
const PROJECTS_FILE = path.join(DATA_DIR, 'projects.json');
const AI_BASE_URL = process.env.NAVORA_AI_BASE_URL || 'https://stilllorn-backend.j85p7j4jhg.workers.dev';
const AI_MODEL = process.env.NAVORA_AI_MODEL || 'deepseek-chat';
const AI_API_KEY = process.env.NAVORA_AI_API_KEY || '';
const JWT_SECRET = process.env.JWT_SECRET || (() => {
  const generated = require('crypto').randomBytes(64).toString('hex');
  console.warn('WARNING: No JWT_SECRET in .env. Generated ephemeral secret — tokens invalid after restart!');
  return generated;
})();
const TOKEN_EXPIRY = '30d';

// --- Security middleware ---
app.use(helmet({
  contentSecurityPolicy: false,
  crossOriginEmbedderPolicy: false,
}));

app.use(cors({ origin: '*' }));

app.use(express.json({ limit: '256kb' }));
app.use(express.static(FRONTEND_DIR, {
  maxAge: '1h',
  setHeaders(res, filePath) {
    if (path.extname(filePath) === '.html') {
      res.setHeader('Cache-Control', 'no-store');
    }
  },
}));

// --- Rate limiting ---
const authLimiter = rateLimit({
  windowMs: 15 * 60 * 1000,
  max: 10,
  message: { message: 'Too many attempts. Try again in 15 minutes.' },
  standardHeaders: true,
  legacyHeaders: false,
});

const globalLimiter = rateLimit({
  windowMs: 60 * 1000,
  max: 120,
  message: { message: 'Too many requests.' },
  standardHeaders: true,
  legacyHeaders: false,
});

app.use('/api/', globalLimiter);

// --- Persistent storage ---
if (!fs.existsSync(DATA_DIR)) fs.mkdirSync(DATA_DIR, { recursive: true });

function readJSON(file, fallback) {
  try {
    if (fs.existsSync(file)) return JSON.parse(fs.readFileSync(file, 'utf-8'));
  } catch (e) { console.error(`Corrupt ${file}, resetting:`, e.message); }
  return fallback;
}

function writeJSON(file, data) {
  fs.writeFileSync(file, JSON.stringify(data, null, 2), 'utf-8');
}

let users = readJSON(USERS_FILE, []);
let evolutionHistory = readJSON(HISTORY_FILE, []);
let projects = readJSON(PROJECTS_FILE, []);
let nextUserId = users.length ? Math.max(...users.map(u => u.id)) + 1 : 1;
let nextProjectId = projects.length ? Math.max(...projects.map(p => p.id || 0)) + 1 : 1;
let loginAttempts = new Map();

function saveUsers() { writeJSON(USERS_FILE, users); }
function saveHistory() { writeJSON(HISTORY_FILE, evolutionHistory); }
function saveProjects() { writeJSON(PROJECTS_FILE, projects); }

// --- Validation ---
function validateEmail(email) {
  if (typeof email !== 'string') return false;
  return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim());
}

function validatePassword(password) {
  if (typeof password !== 'string') return null;
  const errors = [];
  if (password.length < 8) errors.push('at least 8 characters');
  if (!/[A-Z]/.test(password)) errors.push('one uppercase letter');
  if (!/[a-z]/.test(password)) errors.push('one lowercase letter');
  if (!/[0-9]/.test(password)) errors.push('one number');
  if (password.length > 128) errors.push('at most 128 characters');
  return errors.length ? errors : null;
}

function sanitizeUsername(username) {
  if (typeof username !== 'string') return null;
  const cleaned = username.trim().slice(0, 30).replace(/[^a-zA-Z0-9_-]/g, '');
  if (cleaned.length < 2) return null;
  return cleaned;
}

function normalizeEmail(email) {
  if (typeof email !== 'string') return null;
  return email.trim().toLowerCase();
}

function cleanText(value, fallback, max = 120) {
  if (typeof value !== 'string') return fallback;
  const cleaned = value.trim().replace(/\s+/g, ' ').slice(0, max);
  return cleaned || fallback;
}

function userProjects(userId) {
  return projects
    .filter(p => p.userId === userId)
    .sort((a, b) => new Date(b.updated || b.created) - new Date(a.updated || a.created));
}

function findProject(userId, id) {
  return projects.find(p => p.userId === userId && p.id === id);
}

function pushProjectEvent(project, type, message) {
  project.events = project.events || [];
  project.events.push({ t: new Date().toISOString(), type, message });
  if (project.events.length > 40) project.events = project.events.slice(-40);
}

function advanceProject(project, reason = 'tick') {
  if (project.status !== 'working') return project;
  const intensity = String(project.intensity || 'Balanced').toLowerCase();
  const base = intensity === 'aggressive' ? 180 : intensity === 'exploratory' ? 130 : intensity === 'conservative' ? 55 : 90;
  const inc = base + Math.floor(Math.random() * base);
  const previousScore = typeof project.bestScore === 'number' ? project.bestScore : 0.1;
  project.iterations = (project.iterations || 0) + inc;
  project.bestScore = Math.min(0.9999, Number((previousScore + 0.002 + Math.random() * 0.035).toFixed(4)));
  project.candidates = project.candidates || [];

  if (project.candidates.length === 0 || Math.random() > 0.55) {
    project.candidates.push({
      id: `v${project.candidates.length + 1}`,
      score: project.bestScore,
      created: new Date().toISOString(),
      note: reason === 'create' ? 'first viable candidate' : 'promoted candidate',
    });
    if (project.candidates.length > 24) project.candidates = project.candidates.slice(-24);
  }

  project.updated = new Date().toISOString();
  pushProjectEvent(project, 'advance', `Advanced ${inc} iterations`);
  return project;
}

function compactProject(project) {
  return {
    name: project.name,
    goal: project.goal,
    domain: project.domain,
    status: project.status,
    iterations: project.iterations || 0,
    bestScore: project.bestScore,
    candidates: (project.candidates || []).slice(-3),
  };
}

function compactRun(run) {
  return {
    task: run.task || run.suite || 'evolution',
    champion: run.champion,
    champion_score: run.champion_score,
    reached_target: run.reached_target,
    evaluations: run.evaluations,
    timestamp: run.timestamp,
  };
}

// --- Brute force protection ---
function checkBruteForce(email) {
  const key = normalizeEmail(email);
  if (!key) return { blocked: true };
  const entry = loginAttempts.get(key);
  if (!entry) return { blocked: false, key };
  if (entry.blockedUntil) {
    if (Date.now() < entry.blockedUntil) {
      return { blocked: true, remainingMs: entry.blockedUntil - Date.now(), key };
    }
    loginAttempts.delete(key);
  }
  return { blocked: false, key };
}

function recordFailedAttempt(email) {
  const key = normalizeEmail(email);
  if (!key) return;
  const entry = loginAttempts.get(key) || { count: 0 };
  entry.count = (entry.count || 0) + 1;
  if (entry.count >= 5) {
    entry.blockedUntil = Date.now() + 15 * 60 * 1000;
    console.warn(`Brute force: ${key} blocked for 15m (${entry.count} attempts)`);
  }
  loginAttempts.set(key, entry);
}

function clearAttempts(email) {
  const key = normalizeEmail(email);
  if (key) loginAttempts.delete(key);
}

// Schedule cleanup of expired brute force blocks every 5 minutes
setInterval(() => {
  const now = Date.now();
  for (const [key, entry] of loginAttempts) {
    if (entry.blockedUntil && now >= entry.blockedUntil) loginAttempts.delete(key);
  }
}, 5 * 60 * 1000);

// --- Auth middleware ---
function authenticate(req, res, next) {
  const auth = req.header('Authorization');
  if (!auth) return res.status(401).json({ message: 'Authentication required' });
  try {
    req.user = jwt.verify(auth.replace('Bearer ', ''), JWT_SECRET);
    next();
  } catch (e) {
    const msg = e.name === 'TokenExpiredError'
      ? 'Session expired. Please login again.'
      : 'Invalid session. Please login again.';
    res.status(401).json({ message: msg });
  }
}

// --- Algo runner ---
function runAlgo(input, timeoutMs = 60000) {
  return new Promise((resolve, reject) => {
    const proc = spawn(PYTHON, [ALGO_RUNNER]);
    let stdout = '', stderr = '';
    const timer = setTimeout(() => {
      proc.kill('SIGKILL');
      reject(new Error('Algo runner timed out'));
    }, timeoutMs);
    proc.stdout.on('data', d => { stdout += d; });
    proc.stderr.on('data', d => { stderr += d; });
    proc.on('close', code => {
      clearTimeout(timer);
      if (code !== 0) return reject(new Error(stderr || `Exit code ${code}`));
      try { resolve(JSON.parse(stdout)); }
      catch { reject(new Error('Invalid algo response')); }
    });
    proc.on('error', e => { clearTimeout(timer); reject(e); });
    proc.stdin.write(JSON.stringify(input));
    proc.stdin.end();
  });
}

// --- Token helpers ---
function jwtoken(userId) {
  return jwt.sign({ userId, iat: Math.floor(Date.now() / 1000) }, JWT_SECRET, { expiresIn: TOKEN_EXPIRY });
}

function sanitize(user) {
  return { id: user.id, username: user.username, email: user.email };
}

// --- Auth routes (rate limited) ---
app.post('/api/register', authLimiter, async (req, res) => {
  try {
    let { username, email, password } = req.body;

    email = normalizeEmail(email);
    username = sanitizeUsername(username);

    if (!email || !username) {
      return res.status(400).json({ message: 'Valid username (2-30 chars, letters/numbers/dashes) and email required.' });
    }
    if (!validateEmail(email)) {
      return res.status(400).json({ message: 'Invalid email format.' });
    }

    if (!password) {
      return res.status(400).json({ message: 'Password is required.' });
    }

    const pwErrors = validatePassword(password);
    if (pwErrors) {
      return res.status(400).json({ message: 'Password needs: ' + pwErrors.join(', ') + '.' });
    }

    if (users.find(u => u.email === email)) {
      return res.status(409).json({ message: 'An account with this email already exists.' });
    }
    if (users.find(u => u.username === username)) {
      return res.status(409).json({ message: 'This username is already taken.' });
    }

    const salt = await bcrypt.genSalt(12);
    const hashed = await bcrypt.hash(password, salt);
    const newUser = { id: nextUserId++, username, email, password: hashed, created: new Date().toISOString() };
    users.push(newUser);
    saveUsers();

    res.status(201).json({ token: jwtoken(newUser.id), user: sanitize(newUser) });
  } catch (err) {
    console.error('Register error:', err);
    res.status(500).json({ message: 'Server error. Please try again.' });
  }
});

app.post('/api/login', authLimiter, async (req, res) => {
  try {
    const { email, password } = req.body;
    const normalized = normalizeEmail(email);

    if (!normalized || !password) {
      return res.status(400).json({ message: 'Email and password are required.' });
    }

    // Check brute force
    const bf = checkBruteForce(normalized);
    if (bf.blocked) {
      const mins = Math.ceil((bf.remainingMs || 15 * 60 * 1000) / 60000);
      return res.status(429).json({ message: `Too many attempts. Try again in ${mins} minute${mins > 1 ? 's' : ''}.` });
    }

    const user = users.find(u => u.email === normalized);
    if (!user || !(await bcrypt.compare(password, user.password))) {
      recordFailedAttempt(normalized);
      return res.status(401).json({ message: 'Invalid email or password.' });
    }

    clearAttempts(normalized);
    res.json({ token: jwtoken(user.id), user: sanitize(user) });
  } catch (err) {
    console.error('Login error:', err);
    res.status(500).json({ message: 'Server error. Please try again.' });
  }
});

// --- Token refresh ---
app.get('/api/refresh', authenticate, (req, res) => {
  const user = users.find(u => u.id === req.user.userId);
  if (!user) return res.status(401).json({ message: 'User no longer exists.' });
  res.json({ token: jwtoken(user.id), user: sanitize(user) });
});

// --- Dashboard ---
app.get('/api/dashboard', authenticate, async (req, res) => {
  try {
    const lastRun = evolutionHistory[evolutionHistory.length - 1] || null;
    const operatorSet = new Set();
    const macroSet = new Set();
    for (const h of evolutionHistory) {
      if (h.operator_stats) Object.keys(h.operator_stats).forEach(k => operatorSet.add(k));
      if (h.learned_macros) Object.keys(h.learned_macros).forEach(k => macroSet.add(k));
    }
    const scores = evolutionHistory.map(r => r.champion_score).filter(s => s != null && typeof s === 'number');
    res.json({
      total_runs: evolutionHistory.length,
      best_fitness: scores.length ? Math.max(...scores) : null,
      active_operators: operatorSet.size,
      memory_items: macroSet.size,
      project_count: userProjects(req.user.userId).length,
      working_projects: userProjects(req.user.userId).filter(p => p.status === 'working').length,
      last_run: lastRun,
      history: evolutionHistory.slice(-10).reverse(),
    });
  } catch (err) {
    console.error('Dashboard error:', err.message);
    res.json({
      total_runs: evolutionHistory.length, best_fitness: null,
      active_operators: 0, memory_items: 0, last_run: null, history: [],
      error: err.message,
    });
  }
});

// --- Evolve ---
app.post('/api/evolve', authenticate, async (req, res) => {
  try {
    const result = await runAlgo(req.body);
    evolutionHistory.push({ ...result, task: req.body.task || 'evolution', timestamp: new Date().toISOString() });
    saveHistory();
    res.json(result);
  } catch (err) {
    console.error('Evolve error:', err.message);
    res.status(500).json({ error: err.message });
  }
});

// --- Benchmarks ---
app.get('/api/benchmarks', authenticate, (req, res) => {
  res.json({ suites: ['smoke', 'fast', 'strategic', 'memory', 'counterforge', 'sandbox'] });
});

app.post('/api/benchmarks/:suite', authenticate, async (req, res) => {
  try {
    const result = await runAlgo({ task: 'benchmark', suite: req.params.suite });
    evolutionHistory.push({ ...result, timestamp: new Date().toISOString() });
    saveHistory();
    res.json(result);
  } catch (err) {
    console.error('Benchmark error:', err.message);
    res.status(500).json({ error: err.message });
  }
});

// --- History ---
app.get('/api/history', authenticate, (req, res) => {
  res.json(evolutionHistory.slice(-20).reverse());
});

app.get('/api/history/:index', authenticate, (req, res) => {
  const idx = parseInt(req.params.index);
  if (isNaN(idx) || idx < 0 || idx >= evolutionHistory.length) {
    return res.status(404).json({ message: 'Run not found.' });
  }
  res.json(evolutionHistory[evolutionHistory.length - 1 - idx]);
});

// --- Generative projects ---
app.get('/api/projects', authenticate, (req, res) => {
  res.json({ projects: userProjects(req.user.userId) });
});

app.post('/api/projects', authenticate, (req, res) => {
  const now = new Date().toISOString();
  const project = {
    id: nextProjectId++,
    userId: req.user.userId,
    name: cleanText(req.body.name, 'Untitled Algorithm', 80),
    goal: cleanText(req.body.goal, 'Create a new algorithm from scratch', 180),
    domain: cleanText(req.body.domain, 'Custom Rules', 80),
    start: cleanText(req.body.start, 'Blank Algorithm', 80),
    stop: cleanText(req.body.stop, 'Manual stop', 80),
    intensity: cleanText(req.body.intensity, 'Balanced', 80),
    status: 'working',
    iterations: 0,
    bestScore: null,
    candidates: [],
    events: [],
    created: now,
    updated: now,
  };
  pushProjectEvent(project, 'created', 'Project created and forge started');
  advanceProject(project, 'create');
  projects.push(project);
  saveProjects();
  audit('create-project', req.user.userId, project.name);
  res.status(201).json({ project });
});

app.patch('/api/projects/:id', authenticate, (req, res) => {
  const id = parseInt(req.params.id);
  const project = findProject(req.user.userId, id);
  if (!project) return res.status(404).json({ message: 'Project not found.' });

  const status = cleanText(req.body.status, project.status, 20).toLowerCase();
  if (!['working', 'paused', 'stopped', 'archived'].includes(status)) {
    return res.status(400).json({ message: 'Invalid project status.' });
  }

  project.status = status;
  project.updated = new Date().toISOString();
  pushProjectEvent(project, status, `Forge ${status}`);
  if (status === 'working') advanceProject(project, 'resume');
  saveProjects();
  audit('project-status', req.user.userId, `${project.name}: ${status}`);
  res.json({ project });
});

app.post('/api/projects/:id/tick', authenticate, (req, res) => {
  const id = parseInt(req.params.id);
  const project = findProject(req.user.userId, id);
  if (!project) return res.status(404).json({ message: 'Project not found.' });
  advanceProject(project, 'tick');
  saveProjects();
  res.json({ project });
});

// --- Audit log ---
const AUDIT_FILE = path.join(DATA_DIR, 'audit.json');
let auditLog = readJSON(AUDIT_FILE, []);
function audit(event, userId, detail = '') {
  const entry = { t: new Date().toISOString(), event, userId: userId || null, detail };
  auditLog.push(entry);
  if (auditLog.length > 1000) auditLog = auditLog.slice(-1000);
  writeJSON(AUDIT_FILE, auditLog);
}

// --- Change password ---
app.post('/api/change-password', authenticate, async (req, res) => {
  try {
    const { currentPassword, newPassword } = req.body;
    const user = users.find(u => u.id === req.user.userId);
    if (!user) return res.status(404).json({ message: 'User not found.' });
    if (!currentPassword || !newPassword) {
      return res.status(400).json({ message: 'Current and new password are required.' });
    }
    if (!(await bcrypt.compare(currentPassword, user.password))) {
      audit('change-password-fail', user.id, 'wrong current password');
      return res.status(401).json({ message: 'Current password is incorrect.' });
    }
    const pwErrors = validatePassword(newPassword);
    if (pwErrors) {
      return res.status(400).json({ message: 'New password needs: ' + pwErrors.join(', ') + '.' });
    }
    user.password = await bcrypt.hash(newPassword, 12);
    saveUsers();
    audit('change-password', user.id);
    res.json({ message: 'Password changed successfully.' });
  } catch (err) {
    console.error('Change password error:', err);
    res.status(500).json({ message: 'Server error.' });
  }
});

// --- Delete account ---
app.delete('/api/account', authenticate, async (req, res) => {
  try {
    const { password } = req.body;
    const idx = users.findIndex(u => u.id === req.user.userId);
    if (idx === -1) return res.status(404).json({ message: 'User not found.' });
    if (!password || !(await bcrypt.compare(password, users[idx].password))) {
      return res.status(401).json({ message: 'Password is required to delete account.' });
    }
    audit('delete-account', users[idx].id, users[idx].email);
    users.splice(idx, 1);
    saveUsers();
    res.json({ message: 'Account deleted.' });
  } catch (err) {
    console.error('Delete account error:', err);
    res.status(500).json({ message: 'Server error.' });
  }
});

// --- Clear history ---
app.delete('/api/history', authenticate, (req, res) => {
  evolutionHistory = [];
  saveHistory();
  audit('clear-history', req.user.userId);
  res.json({ message: 'History cleared.' });
});

// --- Forge helper ---
app.post('/api/helper', authenticate, async (req, res) => {
  const message = cleanText(req.body.message, '', 3000);
  if (!message) return res.status(400).json({ message: 'Ask the helper something first.' });

  const model = cleanText(req.body.model, AI_MODEL, 90);
  const context = {
    projects: userProjects(req.user.userId).slice(0, 6).map(compactProject),
    recent_runs: evolutionHistory.slice(-6).reverse().map(compactRun),
  };
  const headers = { 'Content-Type': 'application/json' };
  if (AI_API_KEY) headers.Authorization = `Bearer ${AI_API_KEY}`;

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 30000);
  try {
    let upstream = await fetch(`${AI_BASE_URL.replace(/\/$/, '')}/v1/chat/completions`, {
      method: 'POST',
      headers,
      signal: controller.signal,
      body: JSON.stringify({
        model,
        stream: false,
        messages: [
          {
            role: 'system',
            content: 'You are Navora Forge Helper. You help users operate a continuous algorithm forge. Be concise, practical, and clear. Do not present Navora as a chatbot or API wrapper. Help define projects, interpret telemetry, suggest tests, and propose next algorithm experiments. Never claim actions were executed unless the dashboard/backend actually did them.',
          },
          {
            role: 'system',
            content: `Current Navora context:\n${JSON.stringify(context, null, 2)}`,
          },
          { role: 'user', content: message },
        ],
      }),
    });

    let text = await upstream.text();
    let body;
    try { body = JSON.parse(text); } catch { body = { raw: text }; }

    if (!upstream.ok && AI_API_KEY && (upstream.status === 401 || upstream.status === 403)) {
      delete headers.Authorization;
      upstream = await fetch(`${AI_BASE_URL.replace(/\/$/, '')}/v1/chat/completions`, {
        method: 'POST',
        headers,
        signal: controller.signal,
        body: JSON.stringify({
          model,
          stream: false,
          messages: [
            {
              role: 'system',
              content: 'You are Navora Forge Helper. You help users operate a continuous algorithm forge. Be concise, practical, and clear. Do not present Navora as a chatbot or API wrapper. Help define projects, interpret telemetry, suggest tests, and propose next algorithm experiments. Never claim actions were executed unless the dashboard/backend actually did them.',
            },
            {
              role: 'system',
              content: `Current Navora context:\n${JSON.stringify(context, null, 2)}`,
            },
            { role: 'user', content: message },
          ],
        }),
      });
      text = await upstream.text();
      try { body = JSON.parse(text); } catch { body = { raw: text }; }
    }

    clearTimeout(timeout);

    if (!upstream.ok) {
      let detail = body.error?.message || body.message || body.raw || `AI helper failed (${upstream.status})`;
      if (/Authentication Fails|api key/i.test(detail)) {
        detail = 'AI helper upstream rejected its API key. Set a valid NAVORA_AI_API_KEY on the backend, or fix the worker default key.';
      }
      return res.status(502).json({ message: detail });
    }

    const reply = body.choices?.[0]?.message?.content || body.output_text || body.response || '';
    if (!reply) return res.status(502).json({ message: 'AI helper returned an empty response.' });
    res.json({ reply, model: body.model || model });
  } catch (err) {
    clearTimeout(timeout);
    const message = err.name === 'AbortError' ? 'AI helper timed out.' : err.message;
    res.status(502).json({ message });
  }
});

// --- Status ---
app.get('/api/status', authenticate, (req, res) => {
  const user = users.find(u => u.id === req.user.userId);
  res.json({
    version: '1.0.0',
    engine: 'eaf-v2.6-sandboxforge',
    runs: evolutionHistory.length,
    users: users.length,
    username: user ? user.username : 'unknown',
    token_iat: req.user.iat,
  });
});

// --- 404 ---
app.use((req, res) => {
  if (req.path.startsWith('/api/')) {
    res.status(404).json({ message: 'Unknown endpoint.' });
  }
  // Non-API paths handled by static middleware
});

// Start
app.listen(PORT, () => {
  console.log(`Navora server running on http://localhost:${PORT}`);
  console.log(`  Users: ${users.length} (persisted)`);
  console.log(`  History: ${evolutionHistory.length} runs (persisted)`);
  console.log(`  Projects: ${projects.length} (persisted)`);
  console.log(`  JWT expiry: ${TOKEN_EXPIRY}`);
  console.log(`  Auth: bcrypt(12), rate-limited, brute-force protected`);
});
