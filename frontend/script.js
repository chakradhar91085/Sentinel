/* Sentinel console */

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const LABEL_NAMES = {
    toxic: 'Toxic',
    severe_toxic: 'Severe toxic',
    obscene: 'Obscene',
    threat: 'Threat',
    insult: 'Insult',
    identity_hate: 'Identity hate',
};
const ACTIONS = {
    ALLOW: { pill: 'allow', banner: 'safe', title: 'Looks fine — publish it', label: 'Allowed' },
    FLAG_FOR_REVIEW: { pill: 'flag', banner: 'review', title: 'Borderline — a person should decide', label: 'Needs review' },
    QUARANTINE: { pill: 'quarantine', banner: 'danger', title: 'Hidden until a moderator reviews it', label: 'Quarantined' },
    BLOCK: { pill: 'block', banner: 'danger', title: 'Blocked by your policy', label: 'Blocked' },
};
const POLICY_KEY = 'sentinel_policy_v2';

const state = {
    labels: Object.keys(LABEL_NAMES),
    presets: {},
    policy: null,          // { preset, category_thresholds, auto_quarantine_threats, blocklist, allowlist }
    queue: [],
    batch: [],
    stream: { timer: null, samples: [], scored: 0, flagged: 0 },
    lastResult: null,
};

document.addEventListener('DOMContentLoaded', async () => {
    initTabs();
    initAnalyze();
    initQueue();
    initBulk();
    initLive();
    await initPolicy();
    renderCategoryBars(null);
    refreshHealth();
    fetchQueue();
});

// ── Helpers ────────────────────────────────────────────────────────────────
function escapeHtml(text) {
    return String(text ?? '')
        .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;').replace(/'/g, '&#039;');
}

function pct(x, digits = 0) {
    return `${((x || 0) * 100).toFixed(digits)}%`;
}

function showToast(message) {
    const toast = document.createElement('div');
    toast.className = 'toast-msg';
    toast.textContent = message;
    $('#toastContainer').appendChild(toast);
    setTimeout(() => toast.remove(), 3000);
}

function actionPill(action) {
    const a = ACTIONS[action] || ACTIONS.ALLOW;
    return `<span class="action-pill ${a.pill}">${a.label}</span>`;
}

function topCategory(categories) {
    let best = null, score = -1;
    for (const [k, v] of Object.entries(categories || {})) if (v > score) { best = k; score = v; }
    return { label: best, score };
}

const ADMIN_KEY = 'sentinel_admin_key';

function adminKey() {
    try { return localStorage.getItem(ADMIN_KEY) || ''; } catch { return ''; }
}

async function api(path, body) {
    const headers = adminKey() ? { 'X-API-Key': adminKey() } : {};
    const res = await fetch(path, body === undefined ? { headers } : {
        method: 'POST',
        headers: { ...headers, 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
    });
    if (!res.ok) {
        const detail = await res.json().catch(() => ({}));
        const message = typeof detail.detail === 'string' ? detail.detail : `Server returned ${res.status}`;
        throw Object.assign(new Error(message), { status: res.status });
    }
    return res.json();
}

function requestPolicy() {
    const { preset, ...overrides } = state.policy;
    return { preset, policy: overrides };
}

// ── Tabs ───────────────────────────────────────────────────────────────────
function initTabs() {
    $$('.nav-tab').forEach(tab => tab.addEventListener('click', () => switchTab(tab.dataset.tab)));
    $$('[data-goto]').forEach(link => link.addEventListener('click', (e) => {
        e.preventDefault();
        switchTab(link.dataset.goto);
    }));
}

function switchTab(id) {
    $$('.nav-tab').forEach(t => {
        t.classList.toggle('active', t.dataset.tab === id);
        t.setAttribute('aria-selected', t.dataset.tab === id);
    });
    $$('.tab-view').forEach(v => v.classList.toggle('hidden', v.id !== `view-${id}`));
    if (id === 'queue') fetchQueue();
    if (id === 'model') loadModelReport();
}

async function refreshHealth() {
    try {
        const health = await api('/health');
        $('#activeEngineLabel').textContent = health.engine;
        $('#enginePulse').classList.toggle('online', !health.engine.includes('fallback'));
    } catch {
        $('#activeEngineLabel').textContent = 'Server unreachable';
        $('#enginePulse').classList.remove('online');
    }
}

// ── Analyze ────────────────────────────────────────────────────────────────
function initAnalyze() {
    const input = $('#mainCommentInput');
    const updateCount = () => { $('#charCountDisplay').textContent = `${input.value.length.toLocaleString()} / 5,000`; };
    input.addEventListener('input', updateCount);
    input.addEventListener('keydown', (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); runAnalyze(); }
    });
    $('#analyzeBtn').addEventListener('click', runAnalyze);
    $('#clearInputBtn').addEventListener('click', () => { input.value = ''; updateCount(); input.focus(); });
    $$('.pill-preset').forEach(btn => btn.addEventListener('click', () => {
        input.value = btn.dataset.text;
        updateCount();
        runAnalyze();
    }));
    $('#applyRewriteBtn').addEventListener('click', () => {
        input.value = $('#suggestedRewriteText').textContent;
        updateCount();
        runAnalyze();
    });
}

async function runAnalyze() {
    const text = $('#mainCommentInput').value.trim();
    if (!text) { showToast('Type a comment first'); return; }
    setLoading(true);
    try {
        const result = await api('/api/predict', { text, ...requestPolicy() });
        state.lastResult = result;
        renderResult(result);
        fetchQueue();
    } catch (err) {
        showToast(`Analysis failed: ${err.message}`);
    } finally {
        setLoading(false);
    }
}

function setLoading(on) {
    const btn = $('#analyzeBtn');
    btn.disabled = on;
    btn.querySelector('.btn-text').classList.toggle('hidden', on);
    btn.querySelector('.btn-loading').classList.toggle('hidden', !on);
}

function renderResult(r) {
    const a = ACTIONS[r.recommended_action] || ACTIONS.ALLOW;
    $('#verdictBanner').className = `card glass-panel verdict-banner ${a.banner}`;
    $('#actionPill').className = `action-pill ${a.pill}`;
    $('#actionPill').textContent = a.label;
    $('#latencyPill').textContent = `${Math.round(r.latency_ms)} ms`;
    $('#verdictHeading').textContent = a.title;
    const highest = r.recommended_action === 'ALLOW' && r.top_category
        ? ` Highest score: ${LABEL_NAMES[r.top_category]} ${pct(r.overall_score)}.` : '';
    $('#verdictDetail').textContent = r.action_reason + highest;

    renderCategoryBars(r);
    renderHeatmap(r.tokens);

    const hasRewrite = Boolean(r.suggested_rewrite);
    $('#rewriteCard').classList.toggle('hidden', !hasRewrite);
    if (hasRewrite) $('#suggestedRewriteText').textContent = r.suggested_rewrite;

    const cases = r.similar_cases || [];
    $('#similarCard').classList.toggle('hidden', !cases.length);
    $('#similarCasesView').innerHTML = renderSimilarCases(cases, false);
}

function renderCategoryBars(r) {
    const thresholds = state.policy ? state.policy.category_thresholds : {};
    const flagged = new Set(r ? r.flagged_categories : []);
    $('#categoryBarsList').innerHTML = state.labels.map(label => {
        const score = r ? r.categories[label] : 0;
        const thr = thresholds[label] ?? 0.5;
        return `
            <div class="cat-bar-item ${flagged.has(label) ? 'is-flagged' : ''}">
                <div class="cat-bar-label">
                    <span class="cat-name">${LABEL_NAMES[label]}${flagged.has(label) ? ' <span class="flag-chip">flagged</span>' : ''}</span>
                    <span class="cat-pct">${r ? pct(score, 1) : '—'}</span>
                </div>
                <div class="cat-track">
                    <div class="cat-fill" style="width:${score * 100}%"></div>
                    <div class="cat-threshold" style="left:${thr * 100}%" title="Threshold ${thr.toFixed(2)}"></div>
                </div>
            </div>`;
    }).join('');
}

function renderHeatmap(tokens) {
    const view = $('#tokenHeatmapView');
    if (!tokens || !tokens.length) {
        view.innerHTML = '<p class="placeholder-text">No explanation for this comment (score too low or text too long).</p>';
        return;
    }
    const anyEffect = tokens.some(t => t.severity !== 'neutral');
    view.innerHTML = tokens.map(t => {
        const tip = t.severity === 'neutral' ? '' : `<span class="token-tooltip"><strong>${escapeHtml(t.text)}</strong><br>${escapeHtml(t.reason)}</span>`;
        return `<span class="token-span ${t.severity}">${escapeHtml(t.text)}${tip}</span>`;
    }).join('') + (anyEffect ? '' : '<p class="placeholder-text">No single word changes the score much — the model is reading the sentence as a whole.</p>');
}

function caseLabel(c) {
    if (c.source === 'moderator') return `Moderator: ${(ACTIONS[c.decision] || {}).label || c.decision}`;
    return c.decision === 'toxic' ? 'Labeled toxic' : 'Labeled clean';
}

function renderSimilarCases(cases, withTitle = true) {
    if (!cases || !cases.length) return '';
    const rows = cases.slice(0, 3).map(c => `
        <li class="similar-case">
            <span class="similar-case-text">${escapeHtml(c.text)}</span>
            <span class="similar-case-meta">
                <span class="similar-case-decision ${c.decision === 'toxic' || ['QUARANTINE', 'BLOCK'].includes(c.decision) ? 'bad' : 'good'}">${escapeHtml(caseLabel(c))}</span>
                <span class="latency-pill">${Math.round(c.similarity * 100)}% similar</span>
            </span>
        </li>`).join('');
    return `
        <div class="similar-cases">
            ${withTitle ? '<span class="similar-cases-title">Similar past cases</span>' : ''}
            <ul>${rows}</ul>
        </div>`;
}

// ── Review queue ───────────────────────────────────────────────────────────
function initQueue() {
    $('#refreshQueueBtn').addEventListener('click', fetchQueue);
    $('#queueListContainer').addEventListener('click', async (e) => {
        const btn = e.target.closest('[data-decision]');
        if (!btn) return;
        try {
            await api('/api/queue/action', { item_id: btn.dataset.id, action: btn.dataset.decision });
            showToast(`Saved: ${ACTIONS[btn.dataset.decision].label}`);
            fetchQueue();
        } catch (err) {
            showToast(`Could not save decision: ${err.message}`);
        }
    });
    $('#queueListContainer').addEventListener('submit', (e) => {
        e.preventDefault();
        try { localStorage.setItem(ADMIN_KEY, $('#adminKeyInput').value.trim()); } catch { /* private mode */ }
        fetchQueue();
    });
}

async function fetchQueue() {
    try {
        state.queue = (await api('/api/queue')).queue || [];
        renderQueue();
    } catch (err) {
        if (err.status === 401 || err.status === 403) renderQueueLocked(err.message);
        /* otherwise the server is down; the sidebar shows it */
    }
}

function renderQueueLocked(message) {
    $('#tabQueueBadge').textContent = '–';
    $('#queueResolvedNote').textContent = '';
    $('#queueListContainer').innerHTML = `
        <p class="placeholder-text">${escapeHtml(message)}</p>
        <form class="add-tag-row">
            <input type="password" id="adminKeyInput" class="tag-input" placeholder="Admin key" autocomplete="off" aria-label="Admin key">
            <button type="submit" class="btn-secondary-action sm">Unlock</button>
        </form>`;
}

function renderQueue() {
    const pending = state.queue.filter(q => q.status === 'PENDING');
    const resolved = state.queue.length - pending.length;
    $('#tabQueueBadge').textContent = pending.length;
    $('#queueResolvedNote').textContent = resolved ? `${resolved} already decided` : '';

    const box = $('#queueListContainer');
    if (!pending.length) {
        box.innerHTML = '<p class="placeholder-text">Nothing to review. Analyze a toxic comment or start the live demo to fill the queue.</p>';
        return;
    }
    box.innerHTML = pending.map(item => `
        <div class="queue-card-item">
            <div class="queue-card-header">
                <div>${actionPill(item.action)} <span class="queue-reason">${escapeHtml(item.reason)}</span></div>
                <span class="latency-pill">${escapeHtml(item.timestamp)}</span>
            </div>
            <div class="queue-comment">${escapeHtml(item.text)}</div>
            ${renderSimilarCases(item.similar_cases)}
            <div class="queue-actions-row">
                <span class="gauge-number">${item.categories.map(c => LABEL_NAMES[c] || c).join(' · ') || '—'} · ${pct(item.score)}</span>
                <div class="queue-btn-group">
                    <button class="btn-secondary-action sm" data-id="${item.id}" data-decision="ALLOW">Allow</button>
                    <button class="btn-primary-action sm" data-id="${item.id}" data-decision="QUARANTINE">Quarantine</button>
                    <button class="btn-danger-action sm" data-id="${item.id}" data-decision="BLOCK">Block</button>
                </div>
            </div>
        </div>`).join('');
}

// ── Bulk scan ──────────────────────────────────────────────────────────────
function initBulk() {
    const drop = $('#batchDropzone');
    const input = $('#batchFileInput');
    $('#browseFileBtn').addEventListener('click', (e) => { e.stopPropagation(); input.click(); });
    drop.addEventListener('click', () => input.click());
    drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('dragover'); });
    drop.addEventListener('dragleave', () => drop.classList.remove('dragover'));
    drop.addEventListener('drop', (e) => {
        e.preventDefault();
        drop.classList.remove('dragover');
        if (e.dataTransfer.files.length) readFile(e.dataTransfer.files[0]);
    });
    input.addEventListener('change', () => { if (input.files.length) readFile(input.files[0]); input.value = ''; });
    $('#loadSampleBatchBtn').addEventListener('click', async () => {
        const res = await fetch('sample_comments.csv');
        if (!res.ok) { showToast('Sample file missing'); return; }
        runBulk(parseCSV(await res.text()));
    });
    $('#exportBatchResultsBtn').addEventListener('click', exportCSV);
    $('#batchFilterStatus').addEventListener('change', renderBulkTable);
}

function readFile(file) {
    const reader = new FileReader();
    reader.onload = () => {
        try {
            if (file.name.toLowerCase().endsWith('.json')) {
                const parsed = JSON.parse(reader.result);
                runBulk((Array.isArray(parsed) ? parsed : []).map(p => typeof p === 'string' ? p : (p.text || p.comment_text || '')));
            } else {
                runBulk(parseCSV(reader.result));
            }
        } catch {
            showToast('Could not read that file');
        }
    };
    reader.readAsText(file);
}

function parseCSV(text) {
    // Minimal CSV parser: quoted fields, escaped quotes, commas/newlines inside quotes
    const rows = [];
    let row = [], field = '', quoted = false;
    for (let i = 0; i < text.length; i++) {
        const ch = text[i];
        if (quoted) {
            if (ch === '"' && text[i + 1] === '"') { field += '"'; i++; }
            else if (ch === '"') quoted = false;
            else field += ch;
        } else if (ch === '"') quoted = true;
        else if (ch === ',') { row.push(field); field = ''; }
        else if (ch === '\n' || ch === '\r') {
            if (ch === '\r' && text[i + 1] === '\n') i++;
            row.push(field); rows.push(row); row = []; field = '';
        } else field += ch;
    }
    if (field || row.length) { row.push(field); rows.push(row); }

    const header = (rows.shift() || []).map(h => h.trim().toLowerCase());
    let col = header.findIndex(h => ['comment_text', 'text', 'comment', 'message'].includes(h));
    if (col < 0) col = 0;
    return rows.map(r => (r[col] || '').trim()).filter(Boolean);
}

async function runBulk(texts) {
    texts = texts.filter(Boolean).slice(0, 500);
    if (!texts.length) { showToast('No comments found in that file'); return; }
    $('#batchProgressWrapper').classList.remove('hidden');
    $('#batchProgressLabel').textContent = `Scoring ${texts.length} comments…`;
    $('#batchSummaryCards').classList.add('hidden');
    $('#batchTableCard').classList.add('hidden');
    try {
        const data = await api('/api/predict_batch', { texts, ...requestPolicy() });
        state.batch = data.items;
        const b = data.action_breakdown;
        $('#batchTotalVal').textContent = data.total_scanned;
        $('#batchAllowVal').textContent = b.ALLOW;
        $('#batchReviewVal').textContent = b.FLAG_FOR_REVIEW;
        $('#batchQuarantineVal').textContent = b.QUARANTINE + b.BLOCK;
        $('#batchSummaryCards').classList.remove('hidden');
        $('#batchTableCard').classList.remove('hidden');
        $('#exportBatchResultsBtn').classList.remove('hidden');
        renderBulkTable();
    } catch (err) {
        showToast(`Bulk scan failed: ${err.message}`);
    } finally {
        $('#batchProgressWrapper').classList.add('hidden');
    }
}

function renderBulkTable() {
    const filter = $('#batchFilterStatus').value;
    const rows = state.batch
        .map((item, i) => ({ item, i }))
        .filter(({ item }) => filter === 'ALL' || (filter === 'ALLOW') === (item.recommended_action === 'ALLOW'));
    $('#batchTableBody').innerHTML = rows.map(({ item, i }) => {
        const top = topCategory(item.categories);
        return `<tr>
            <td>${i + 1}</td>
            <td>${escapeHtml(item.text)}</td>
            <td>${actionPill(item.recommended_action)}</td>
            <td>${LABEL_NAMES[top.label] || '—'} · ${pct(top.score)}</td>
        </tr>`;
    }).join('');
}

function exportCSV() {
    const q = (s) => `"${String(s).replace(/"/g, '""')}"`;
    const header = ['text', 'decision', 'reason', ...state.labels].join(',');
    const lines = state.batch.map(r => [q(r.text), r.recommended_action, q(r.action_reason), ...state.labels.map(l => r.categories[l])].join(','));
    const url = URL.createObjectURL(new Blob([[header, ...lines].join('\n')], { type: 'text/csv' }));
    const a = Object.assign(document.createElement('a'), { href: url, download: 'sentinel_results.csv' });
    a.click();
    URL.revokeObjectURL(url);
}

// ── Live demo ──────────────────────────────────────────────────────────────
function initLive() {
    $('#streamToggleBtn').addEventListener('click', async () => {
        if (state.stream.timer) return stopStream();
        if (!state.stream.samples.length) state.stream.samples = (await api('/api/stream/sample')).samples;
        $('#streamFeedList .placeholder-text')?.remove();
        state.stream.timer = setInterval(() => {
            const s = state.stream.samples;
            scoreStreamMessage(s[Math.floor(Math.random() * s.length)]);
        }, 1800);
        $('#streamToggleBtn').textContent = 'Pause';
    });
    $('#injectRaidBtn').addEventListener('click', () => {
        $('#streamFeedList .placeholder-text')?.remove();
        [
            { user: 'RaidBot_01', text: 'You are the biggest loser on this site, uninstall your PC!', platform: 'Twitch' },
            { user: 'TrollArmy_99', text: 'I hate you so much, stop streaming you idiot clown!', platform: 'YouTube' },
            { user: 'ChaosSpammer', text: 'Shut up and go die, nobody likes your garbage stream.', platform: 'Discord' },
        ].forEach((m, i) => setTimeout(() => scoreStreamMessage(m), i * 400));
    });
    $('#clearStreamBtn').addEventListener('click', () => {
        $('#streamFeedList').innerHTML = '';
        Object.assign(state.stream, { scored: 0, flagged: 0 });
        updateStreamMetrics();
    });
}

function stopStream() {
    clearInterval(state.stream.timer);
    state.stream.timer = null;
    $('#streamToggleBtn').textContent = 'Start';
}

async function scoreStreamMessage(msg) {
    try {
        const r = await api('/api/predict', { text: msg.text, ...requestPolicy() });
        state.stream.scored++;
        if (r.recommended_action !== 'ALLOW') state.stream.flagged++;
        const a = ACTIONS[r.recommended_action];
        const feed = $('#streamFeedList');
        const row = document.createElement('div');
        row.className = `stream-feed-item ${a.banner === 'danger' ? 'quarantined' : a.banner === 'review' ? 'flagged' : ''}`;
        row.innerHTML = `
            <div class="stream-item-main">
                <div class="stream-user-info">
                    <span class="stream-username">@${escapeHtml(msg.user)}</span>
                    <span class="stream-platform-badge">${escapeHtml(msg.platform)}</span>
                </div>
                <p class="stream-comment-text">${escapeHtml(msg.text)}</p>
            </div>
            <div class="stream-action-status">${actionPill(r.recommended_action)}</div>`;
        feed.prepend(row);
        while (feed.children.length > 40) feed.lastChild.remove();
        updateStreamMetrics();
        if (r.recommended_action !== 'ALLOW') fetchQueue();
    } catch (err) {
        stopStream();
        showToast(`Live demo stopped: ${err.message}`);
    }
}

function updateStreamMetrics() {
    const { scored, flagged } = state.stream;
    $('#streamProcessedCount').textContent = scored;
    $('#streamFlaggedCount').textContent = flagged;
    $('#streamToxicityRate').textContent = scored ? pct(flagged / scored) : '0%';
}

// ── Settings (policy) ──────────────────────────────────────────────────────
async function initPolicy() {
    try {
        const data = await api('/api/policy');
        state.labels = data.labels;
        state.presets = data.presets;
    } catch {
        showToast('Could not load policy presets');
        return;
    }
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem(POLICY_KEY)); } catch { /* private mode */ }
    state.policy = saved && state.presets[saved.preset] ? saved : presetPolicy('standard');

    $('#presetCards').innerHTML = Object.entries(state.presets).map(([id, p]) => `
        <div class="preset-card" data-preset="${id}">
            <h4>${escapeHtml(p.name)}</h4>
            <p>${escapeHtml(p.description)}</p>
        </div>`).join('');
    $$('.preset-card').forEach(card => card.addEventListener('click', () => {
        state.policy = presetPolicy(card.dataset.preset);
        savePolicy();
    }));

    $('#thresholdSliders').innerHTML = state.labels.map(l => `
        <div class="slider-group">
            <div class="slider-header"><span>${LABEL_NAMES[l]}</span><span class="slider-val" id="val-${l}"></span></div>
            <input type="range" class="range-slider" data-label="${l}" min="0.05" max="0.95" step="0.05">
        </div>`).join('');
    $$('#thresholdSliders input').forEach(s => s.addEventListener('input', () => {
        state.policy.category_thresholds[s.dataset.label] = Number(s.value);
        savePolicy();
    }));
    $('#autoQuarantineToggle').addEventListener('change', (e) => {
        state.policy.auto_quarantine_threats = e.target.checked;
        savePolicy();
    });
    for (const type of ['blocklist', 'allowlist']) {
        const field = $(`#new${type[0].toUpperCase()}${type.slice(1)}Input`);
        const add = () => {
            const phrase = field.value.trim().toLowerCase();
            if (phrase && !state.policy[type].includes(phrase)) state.policy[type].push(phrase);
            field.value = '';
            savePolicy();
        };
        $(`#add${type[0].toUpperCase()}${type.slice(1)}Btn`).addEventListener('click', add);
        field.addEventListener('keydown', (e) => { if (e.key === 'Enter') add(); });
        $(`#${type}TagsContainer`).addEventListener('click', (e) => {
            const tag = e.target.closest('[data-remove]');
            if (!tag) return;
            state.policy[type] = state.policy[type].filter(p => p !== tag.dataset.remove);
            savePolicy();
        });
    }
    $('#resetPolicyBtn').addEventListener('click', () => {
        state.policy = presetPolicy(state.policy.preset);
        savePolicy();
    });
    renderPolicy();
}

function presetPolicy(id) {
    const p = state.presets[id];
    return {
        preset: id,
        category_thresholds: { ...p.category_thresholds },
        auto_quarantine_threats: p.auto_quarantine_threats,
        blocklist: [...p.blocklist],
        allowlist: [...p.allowlist],
    };
}

function savePolicy() {
    try { localStorage.setItem(POLICY_KEY, JSON.stringify(state.policy)); } catch { /* private mode */ }
    renderPolicy();
    if (state.lastResult) renderCategoryBars(state.lastResult);
}

function renderPolicy() {
    const p = state.policy;
    const preset = state.presets[p.preset];
    const base = preset.category_thresholds;
    const edited = state.labels.some(l => base[l] !== p.category_thresholds[l]) ||
        p.auto_quarantine_threats !== preset.auto_quarantine_threats ||
        p.blocklist.join() !== preset.blocklist.join() || p.allowlist.join() !== preset.allowlist.join();

    $('#activePolicyBadge').textContent = `${preset.name}${edited ? ' (edited)' : ''}`;
    $$('.preset-card').forEach(c => c.classList.toggle('active', c.dataset.preset === p.preset));
    $$('#thresholdSliders input').forEach(s => {
        const v = p.category_thresholds[s.dataset.label];
        s.value = v;
        $(`#val-${s.dataset.label}`).textContent = v.toFixed(2);
    });
    $('#autoQuarantineToggle').checked = p.auto_quarantine_threats;
    for (const type of ['blocklist', 'allowlist']) {
        $(`#${type}TagsContainer`).innerHTML = p[type].length
            ? p[type].map(t => `<span class="policy-tag">${escapeHtml(t)} <button class="remove-tag" data-remove="${escapeHtml(t)}" aria-label="Remove ${escapeHtml(t)}">×</button></span>`).join('')
            : '<span class="placeholder-text">None</span>';
    }
    $('#policySavedNote').textContent = edited ? `Edited from the ${preset.name} preset. Saved in this browser.` : 'Changes apply immediately and are saved in this browser.';
}

// ── Model report ───────────────────────────────────────────────────────────
async function loadModelReport() {
    const box = $('#modelReport');
    let r;
    try {
        r = await api('/api/model');
    } catch {
        box.innerHTML = '<p class="placeholder-text">No evaluation results yet. Run <code>python evaluate.py</code> after training.</p>';
        return;
    }
    const table = (m) => `
        <table class="data-table metrics-table">
            <thead><tr><th>Category</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th><th>Threshold</th><th>Test examples</th></tr></thead>
            <tbody>
                ${state.labels.map(l => `<tr><td>${LABEL_NAMES[l]}</td><td>${m[l].precision.toFixed(3)}</td><td>${m[l].recall.toFixed(3)}</td><td><strong>${m[l].f1.toFixed(3)}</strong></td><td>${m[l].auc.toFixed(3)}</td><td>${m[l].threshold.toFixed(2)}</td><td>${m[l].positives.toLocaleString()}</td></tr>`).join('')}
                <tr class="macro-row"><td>Macro average</td><td></td><td></td><td><strong>${m.macro_f1.toFixed(3)}</strong></td><td><strong>${m.macro_auc.toFixed(3)}</strong></td><td></td><td></td></tr>
            </tbody>
        </table>`;
    const before = r.bias_probe_before_augmentation || {};
    const bias = Object.entries(r.bias_probe).sort((a, b) => (before[b[0]] ?? b[1]) - (before[a[0]] ?? a[1]));
    const biasNote = r.bias_probe_before_augmentation
        ? 'Faded bar and first number = model trained without the identity-neutral sentences; solid bar = current model.'
        : '';
    box.innerHTML = `
        <div class="kpi-grid">
            <div class="card glass-panel kpi-card"><span class="kpi-label">Macro F1 (6 categories)</span><span class="kpi-number">${r.distilbert.macro_f1.toFixed(3)}</span></div>
            <div class="card glass-panel kpi-card"><span class="kpi-label">Macro ROC-AUC</span><span class="kpi-number">${r.distilbert.macro_auc.toFixed(3)}</span></div>
            <div class="card glass-panel kpi-card"><span class="kpi-label">Baseline macro F1 (TF-IDF + LR)</span><span class="kpi-number">${r.baseline.macro_f1.toFixed(3)}</span></div>
            <div class="card glass-panel kpi-card"><span class="kpi-label">Latency per comment (${escapeHtml(r.latency_ms.device.toUpperCase())})</span><span class="kpi-number">${r.latency_ms.median.toFixed(0)} ms</span></div>
        </div>
        <div class="card glass-panel">
            <div class="card-header"><div class="card-title-group"><span class="card-title">DistilBERT on ${r.test_size.toLocaleString()} unseen test comments</span><span class="card-subtitle">Thresholds tuned on a separate validation split for the best F1 per category</span></div></div>
            <div class="table-responsive">${table(r.distilbert)}</div>
        </div>
        <div class="card glass-panel">
            <div class="card-header"><div class="card-title-group"><span class="card-title">Baseline: TF-IDF + logistic regression</span><span class="card-subtitle">Same data split, same threshold tuning</span></div></div>
            <div class="table-responsive">${table(r.baseline)}</div>
        </div>
        <div class="card glass-panel">
            <div class="card-header"><div class="card-title-group"><span class="card-title">Identity bias check</span><span class="card-subtitle">Average "toxic" score for neutral sentences like "I am a ___ person." Ideally close to 0 — Jigsaw-trained models are known to over-flag identity words. Training adds identity-neutral sentences (different wording from this test) to counter it. ${biasNote}</span></div></div>
            <div class="bias-grid">${bias.map(([t, v]) => `
                <div class="bias-item">
                    <span>${escapeHtml(t)}</span>
                    <div class="cat-track">
                        ${t in before ? `<div class="cat-fill bias-before" style="width:${before[t] * 100}%"></div>` : ''}
                        <div class="cat-fill" style="width:${v * 100}%"></div>
                    </div>
                    <span class="cat-pct">${t in before ? `${pct(before[t])} → ` : ''}${pct(v, 1)}</span>
                </div>`).join('')}</div>
        </div>`;
}
