/* ==========================================================================
   SENTINEL AI SAFETY SUITE — INTERACTIVE FRONTEND ENGINE
   ========================================================================== */

// ── DOM Utility Selectors ──────────────────────────────────────────────────
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

// ── State Store ────────────────────────────────────────────────────────────
const state = {
    activeTab: 'studio',
    isScanning: false,
    history: [],
    moderatorQueue: [],
    activePolicy: {
        active_preset: 'standard',
        current: {
            global_threshold: 0.50,
            category_thresholds: { toxic: 0.50, severe_toxic: 0.35, hate_speech: 0.40, insult: 0.55, threat: 0.30, obscene: 0.60, harassment: 0.45 },
            blocklist: ['doxx', 'swatting', 'credit card dump'],
            allowlist: ['lmao', 'badass', 'kill it at work']
        }
    },
    streamRunning: false,
    streamInterval: null,
    streamStats: { processed: 0, flagged: 0, totalScoreSum: 0 },
    batchData: [],
    charts: {
        radarSingle: null,
        analyticsLine: null,
        analyticsDoughnut: null,
        analyticsRadar: null,
        analyticsBar: null
    },
    codeSnippets: {}
};

// ── Local Storage Keys ─────────────────────────────────────────────────────
const STORAGE_HISTORY = 'sentinel_audit_history';
try {
    state.history = JSON.parse(localStorage.getItem(STORAGE_HISTORY) || '[]');
} catch { state.history = []; }


// ── Initialization on DOM Ready ────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initStudio();
    initStreamSimulator();
    initBatchScanner();
    initModeratorQueue();
    initPolicyEngine();
    initAnalytics();
    initPlayground();
    initGlobalTelemetry();
    renderHistory();
});


// ── 1. Global Navigation & Tabs ────────────────────────────────────────────
function initNavigation() {
    $$('.nav-tab').forEach(tab => {
        tab.addEventListener('click', () => {
            const target = tab.dataset.tab;
            switchTab(target);
        });
    });

    // Theme Toggle
    const themeBtn = $('#themeToggleBtn');
    if (themeBtn) {
        themeBtn.addEventListener('click', () => {
            document.body.classList.toggle('light-theme');
            showToast('Theme toggled');
        });
    }
}

function switchTab(tabId) {
    state.activeTab = tabId;
    $$('.nav-tab').forEach(t => {
        const isActive = t.dataset.tab === tabId;
        t.classList.toggle('active', isActive);
        t.setAttribute('aria-selected', isActive);
    });

    $$('.tab-view').forEach(view => {
        view.classList.toggle('hidden', view.id !== `view-${tabId}`);
    });

    if (tabId === 'analytics') {
        renderAnalyticsCharts();
    } else if (tabId === 'queue') {
        fetchModeratorQueue();
    }
}


// ── 2. Studio & XAI Scanner ────────────────────────────────────────────────
function initStudio() {
    const input = $('#mainCommentInput');
    const charDisplay = $('#charCountDisplay');
    const analyzeBtn = $('#analyzeBtn');
    const clearBtn = $('#clearInputBtn');

    input.addEventListener('input', () => {
        charDisplay.textContent = `${input.value.length.toLocaleString()} / 5,000`;
    });

    // Keyboard shortcut (Ctrl/Cmd + Enter)
    input.addEventListener('keydown', (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
            e.preventDefault();
            runStudioScan();
        }
    });

    analyzeBtn.addEventListener('click', () => runStudioScan());

    clearBtn.addEventListener('click', () => {
        input.value = '';
        charDisplay.textContent = '0 / 5,000';
        input.focus();
    });

    // Quick Presets
    $$('.pill-preset').forEach(btn => {
        btn.addEventListener('click', () => {
            input.value = btn.dataset.text;
            charDisplay.textContent = `${input.value.length.toLocaleString()} / 5,000`;
            runStudioScan();
        });
    });

    // Reformulator Copy & Apply Buttons
    $('#copyRewriteBtn').addEventListener('click', () => {
        const text = $('#suggestedRewriteText').textContent;
        if (text && text.trim() && !text.includes('will appear here')) {
            navigator.clipboard.writeText(text);
            showToast('Polite rewrite copied to clipboard!');
        }
    });

    $('#applyRewriteBtn').addEventListener('click', () => {
        const text = $('#suggestedRewriteText').textContent;
        if (text && text.trim()) {
            input.value = text;
            charDisplay.textContent = `${input.value.length.toLocaleString()} / 5,000`;
            runStudioScan();
            showToast('Applied polite rewrite to input!');
        }
    });

    $('#clearHistoryBtn').addEventListener('click', () => {
        state.history = [];
        localStorage.removeItem(STORAGE_HISTORY);
        renderHistory();
        showToast('Audit history cleared');
    });
}

async function runStudioScan() {
    const input = $('#mainCommentInput');
    const text = input.value.trim();
    if (!text) {
        showToast('Please enter text to analyze');
        input.focus();
        return;
    }

    setStudioLoading(true);

    try {
        const res = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text })
        });

        if (!res.ok) throw new Error(`Server returned ${res.status}`);
        const data = await res.json();

        renderStudioResults(data);
        saveScanToHistory(data);
        updateGlobalTelemetry();
    } catch (err) {
        console.error('Scan error:', err);
        showToast(`Scan failed: ${err.message}`);
    } finally {
        setStudioLoading(false);
    }
}

function setStudioLoading(isLoading) {
    state.isScanning = isLoading;
    const btn = $('#analyzeBtn');
    const textSpan = btn.querySelector('.btn-text');
    const loadingSpan = btn.querySelector('.btn-loading');

    textSpan.classList.toggle('hidden', isLoading);
    loadingSpan.classList.toggle('hidden', !isLoading);
    btn.disabled = isLoading;
}

function renderStudioResults(data) {
    const verdictBanner = $('#verdictBanner');
    const actionPill = $('#actionPill');
    const latencyPill = $('#latencyPill');
    const verdictHeading = $('#verdictHeading');
    const verdictDetail = $('#verdictDetail');
    const overallScoreNum = $('#overallScoreNumber');
    const overallScoreBar = $('#overallScoreBar');

    // 1. Verdict & Action
    actionPill.className = 'action-pill';
    verdictBanner.className = 'card glass-panel verdict-banner';
    const action = data.recommended_action || 'ALLOW';
    actionPill.textContent = action.replace(/_/g, ' ');

    if (action === 'ALLOW') {
        actionPill.classList.add('allow');
        verdictBanner.classList.add('safe');
        verdictHeading.textContent = 'Clean & Safe Content';
    } else if (action === 'FLAG_FOR_REVIEW') {
        actionPill.classList.add('flag');
        verdictBanner.classList.add('review');
        verdictHeading.textContent = 'Flagged for Human Review';
    } else if (action === 'QUARANTINE') {
        actionPill.classList.add('quarantine');
        verdictBanner.classList.add('danger');
        verdictHeading.textContent = 'High Toxicity / Threat Quarantined';
    } else {
        actionPill.classList.add('block');
        verdictBanner.classList.add('danger');
        verdictHeading.textContent = 'Banned Content Blocked';
    }

    verdictDetail.textContent = data.action_reason || 'Analysis complete.';
    latencyPill.textContent = `${data.latency_ms || 12} ms`;

    // 2. Score Gauge
    const pct = Math.round((data.overall_score || 0) * 100);
    overallScoreNum.textContent = `${pct}%`;
    overallScoreBar.style.width = `${pct}%`;
    overallScoreBar.className = 'gauge-fill';
    if (pct < 35) overallScoreBar.classList.add('safe');
    else if (pct < 65) overallScoreBar.classList.add('review');
    else overallScoreBar.classList.add('danger');

    // 3. Category Bars
    const cats = data.categories || {};
    const catKeys = ['toxic', 'severe_toxic', 'hate_speech', 'insult', 'threat', 'obscene', 'harassment'];
    catKeys.forEach(k => {
        const val = cats[k] !== undefined ? cats[k] : 0.0;
        const valPct = (val * 100).toFixed(1);
        const valElem = $(`#cat-val-${k}`);
        const barElem = $(`#cat-bar-${k}`);
        if (valElem) valElem.textContent = `${valPct}%`;
        if (barElem) barElem.style.width = `${valPct}%`;
    });

    // 4. Token Explainability Heatmap
    renderTokenHeatmap(data.tokens);

    // 5. Tone Reformulator
    const rewriteBox = $('#suggestedRewriteText');
    const rewriteFooter = $('#rewriteFooter');
    if (data.suggested_rewrite && data.suggested_rewrite.trim() !== data.text.trim()) {
        rewriteBox.textContent = data.suggested_rewrite;
        rewriteFooter.classList.remove('hidden');
    } else {
        rewriteBox.innerHTML = '<p class="placeholder-text">Content is already civil or within acceptable bounds.</p>';
        rewriteFooter.classList.add('hidden');
    }

    // 6. Threat Fingerprint Radar Chart
    renderSingleRadarChart(cats);
}

function renderTokenHeatmap(tokens) {
    const container = $('#tokenHeatmapView');
    if (!tokens || tokens.length === 0) {
        container.innerHTML = '<p class="placeholder-text">No token breakdown available for this input.</p>';
        return;
    }

    container.innerHTML = '';
    tokens.forEach(tok => {
        const span = document.createElement('span');
        span.className = `token-span ${tok.severity || 'neutral'}`;
        span.textContent = tok.text;

        if (tok.flagged || tok.severity !== 'neutral') {
            const tooltip = document.createElement('div');
            tooltip.className = 'token-tooltip';
            const catStr = (tok.categories && tok.categories.length) ? ` [${tok.categories.join(', ')}]` : '';
            tooltip.innerHTML = `<strong>${tok.text}</strong> &bull; Score: ${(tok.score * 100).toFixed(0)}%<br>${tok.reason}${catStr}`;
            span.appendChild(tooltip);
        }

        container.appendChild(span);
    });
}

function renderSingleRadarChart(categories) {
    const canvas = $('#singleScanRadarChart');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    const labels = ['Toxic', 'Severe', 'Hate', 'Insult', 'Threat', 'Obscene', 'Harass'];
    const values = [
        categories.toxic || 0,
        categories.severe_toxic || 0,
        categories.hate_speech || 0,
        categories.insult || 0,
        categories.threat || 0,
        categories.obscene || 0,
        categories.harassment || 0
    ].map(v => Math.round(v * 100));

    if (state.charts.radarSingle) {
        state.charts.radarSingle.destroy();
    }

    state.charts.radarSingle = new Chart(ctx, {
        type: 'radar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Harm Intensity %',
                data: values,
                backgroundColor: 'rgba(56, 189, 248, 0.2)',
                borderColor: '#38bdf8',
                borderWidth: 2,
                pointBackgroundColor: '#38bdf8',
                pointRadius: 3
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                r: {
                    min: 0,
                    max: 100,
                    ticks: { display: false, stepSize: 25 },
                    grid: { color: 'rgba(255, 255, 255, 0.07)' },
                    angleLines: { color: 'rgba(255, 255, 255, 0.07)' },
                    pointLabels: { color: '#94a3b8', font: { size: 10, family: "'Plus Jakarta Sans'" } }
                }
            },
            plugins: { legend: { display: false } }
        }
    });
}

function saveScanToHistory(data) {
    const item = {
        text: data.text,
        score: data.overall_score,
        action: data.recommended_action,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
        categories: data.categories
    };
    state.history.unshift(item);
    if (state.history.length > 50) state.history.pop();
    try {
        localStorage.setItem(STORAGE_HISTORY, JSON.stringify(state.history));
    } catch {}
    renderHistory();
}

function renderHistory() {
    const container = $('#studioHistoryList');
    if (!container) return;

    if (state.history.length === 0) {
        container.innerHTML = '<p class="placeholder-text">No scans in this session yet.</p>';
        return;
    }

    container.innerHTML = '';
    state.history.slice(0, 10).forEach(item => {
        const div = document.createElement('div');
        div.className = 'history-item';
        div.innerHTML = `
            <span class="history-text">${escapeHtml(item.text)}</span>
            <div class="history-meta">
                <span class="action-pill ${item.action.toLowerCase()} sm">${item.action}</span>
                <span class="gauge-number">${Math.round(item.score * 100)}%</span>
                <span class="shortcut-hint">${item.timestamp}</span>
            </div>
        `;
        div.addEventListener('click', () => {
            $('#mainCommentInput').value = item.text;
            $('#charCountDisplay').textContent = `${item.text.length} / 5,000`;
            runStudioScan();
        });
        container.appendChild(div);
    });
}


// ── 3. Live Stream Simulator ───────────────────────────────────────────────
function initStreamSimulator() {
    const toggleBtn = $('#streamToggleBtn');
    const toggleText = $('#streamToggleText');
    const injectBtn = $('#injectRaidBtn');
    const clearBtn = $('#clearStreamBtn');

    toggleBtn.addEventListener('click', () => {
        if (state.streamRunning) {
            stopStream();
            toggleText.textContent = 'Start Stream';
        } else {
            startStream();
            toggleText.textContent = 'Pause Stream';
        }
    });

    injectBtn.addEventListener('click', () => {
        injectToxicSurge();
        showToast('⚡ Injected hostile surge into live stream!');
    });

    clearBtn.addEventListener('click', () => {
        $('#streamFeedList').innerHTML = '';
        state.streamStats = { processed: 0, flagged: 0, totalScoreSum: 0 };
        updateStreamMetrics();
    });
}

function startStream() {
    state.streamRunning = true;
    fetch('/api/stream/sample')
        .then(r => r.json())
        .then(data => {
            const samples = data.samples || [];
            state.streamInterval = setInterval(() => {
                const randomItem = samples[Math.floor(Math.random() * samples.length)];
                processStreamComment(randomItem);
            }, 1800);
        });
}

function stopStream() {
    state.streamRunning = false;
    if (state.streamInterval) clearInterval(state.streamInterval);
}

async function processStreamComment(item) {
    try {
        const res = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: item.text })
        });
        const result = await res.json();

        state.streamStats.processed++;
        state.streamStats.totalScoreSum += result.overall_score;
        if (result.is_toxic || result.recommended_action !== 'ALLOW') {
            state.streamStats.flagged++;
        }

        renderStreamItem(item, result);
        updateStreamMetrics();
    } catch (err) {
        console.error('Stream item error:', err);
    }
}

function renderStreamItem(item, result) {
    const feed = $('#streamFeedList');
    const div = document.createElement('div');
    const isQuarantined = result.recommended_action === 'QUARANTINE' || result.recommended_action === 'BLOCK';
    const isFlagged = result.recommended_action === 'FLAG_FOR_REVIEW';

    div.className = `stream-feed-item ${isQuarantined ? 'quarantined' : isFlagged ? 'flagged' : ''}`;
    div.innerHTML = `
        <div class="stream-item-main">
            <div class="stream-user-info">
                <span class="stream-username">@${item.user}</span>
                <span class="stream-platform-badge">${item.platform || 'Social'}</span>
                <span class="latency-pill">${new Date().toLocaleTimeString()}</span>
            </div>
            <p class="stream-comment-text">${escapeHtml(item.text)}</p>
        </div>
        <div class="stream-action-status">
            <span class="action-pill ${result.recommended_action.toLowerCase()}">${result.recommended_action}</span>
        </div>
    `;

    feed.insertBefore(div, feed.firstChild);
    if (feed.children.length > 40) feed.removeChild(feed.lastChild);
}

function injectToxicSurge() {
    const toxicRaid = [
        { user: "RaidBot_01", text: "You are the biggest loser on this website! Destroy your PC!", platform: "Twitch" },
        { user: "TrollArmy_99", text: "I hate you so much, stop streaming you idiot clown!", platform: "YouTube" },
        { user: "ChaosSpammer", text: "Shut up and go die, nobody likes your garbage stream.", platform: "Discord" }
    ];
    toxicRaid.forEach((item, idx) => {
        setTimeout(() => processStreamComment(item), idx * 400);
    });
}

function updateStreamMetrics() {
    const total = state.streamStats.processed;
    const flagged = state.streamStats.flagged;
    const rate = total > 0 ? ((flagged / total) * 100).toFixed(1) : '0.0';

    $('#streamProcessedCount').textContent = total.toLocaleString();
    $('#streamFlaggedCount').textContent = flagged.toLocaleString();
    $('#streamToxicityRate').textContent = `${rate}%`;
    $('#streamThroughput').textContent = state.streamRunning ? '1.2 /s' : '0 /s';
}


// ── 4. Batch Dataset Ingestion ─────────────────────────────────────────────
function initBatchScanner() {
    const dropzone = $('#batchDropzone');
    const fileInput = $('#batchFileInput');
    const browseBtn = $('#browseFileBtn');
    const loadSampleBtn = $('#loadSampleBatchBtn');
    const exportBtn = $('#exportBatchResultsBtn');
    const filterSelect = $('#batchFilterStatus');

    browseBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        fileInput.click();
    });
    dropzone.addEventListener('click', () => fileInput.click());

    dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.classList.add('dragover');
    });
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
    dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.classList.remove('dragover');
        if (e.dataTransfer.files.length) handleBatchFile(e.dataTransfer.files[0]);
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length) handleBatchFile(fileInput.files[0]);
    });

    loadSampleBtn.addEventListener('click', () => {
        loadSampleCSV();
    });

    exportBtn.addEventListener('click', () => {
        exportBatchCSV();
    });

    filterSelect.addEventListener('change', () => {
        renderBatchTable();
    });
}

async function loadSampleCSV() {
    try {
        const res = await fetch('/sample_comments.csv');
        const csvText = await res.text();
        parseAndProcessCSV(csvText);
    } catch {
        // Fallback sample list
        const sampleTexts = [
            "You are doing a fantastic job on this presentation, thank you!",
            "Shut up you absolute idiot, no one wants to hear your garbage opinions.",
            "Can we schedule a quick sync tomorrow at 10 AM to discuss the roadmap?",
            "I will find you and make you pay for what you did, watch your back.",
            "This code is full of bugs and needs serious refactoring before release.",
            "You are the most pathetic and worthless loser I have ever seen.",
            "Happy birthday! Hope you have a wonderful celebration with your family!",
            "Why do you always act like a clown in team meetings? Stop talking.",
            "The server response time improved by 40% after applying the database index.",
            "Get out of here you disgusting trash, nobody likes you.",
            "Let me know if you need any help setting up the development environment.",
            "I hate everything about your attitude, you are complete scum."
        ];
        runBatchScan(sampleTexts);
    }
}

function handleBatchFile(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
        const text = e.target.result;
        if (file.name.endsWith('.json')) {
            try {
                const parsed = JSON.parse(text);
                const items = Array.isArray(parsed) ? parsed.map(p => typeof p === 'string' ? p : p.text || JSON.stringify(p)) : [];
                runBatchScan(items);
            } catch (err) {
                showToast('Failed to parse JSON file');
            }
        } else {
            parseAndProcessCSV(text);
        }
    };
    reader.readAsText(file);
}

function parseAndProcessCSV(csvContent) {
    const lines = csvContent.split(/\r?\n/).map(l => l.trim()).filter(Boolean);
    if (lines.length <= 1) {
        showToast('CSV file is empty or invalid');
        return;
    }

    const comments = [];
    for (let i = 1; i < lines.length; i++) {
        const line = lines[i];
        // Match standard CSV quotes or comma split
        const match = line.match(/(?:^|,)("(?:[^"]|"")*"|[^,]*)/g);
        if (match && match.length >= 2) {
            let col = match[1].replace(/^,/, '').trim();
            if (col.startsWith('"') && col.endsWith('"')) col = col.slice(1, -1).replace(/""/g, '"');
            if (col) comments.push(col);
        } else {
            comments.push(line);
        }
    }

    runBatchScan(comments.slice(0, 100)); // Scan up to 100 rows
}

async function runBatchScan(texts) {
    if (!texts.length) return;

    $('#batchProgressWrapper').classList.remove('hidden');
    $('#batchSummaryCards').classList.add('hidden');
    $('#batchTableCard').classList.add('hidden');
    $('#batchProgressBar').style.width = '20%';
    $('#batchProgressPct').textContent = '20%';

    try {
        const res = await fetch('/api/predict_batch', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ texts })
        });
        const data = await res.json();

        $('#batchProgressBar').style.width = '100%';
        $('#batchProgressPct').textContent = '100%';

        state.batchData = data.items || [];

        setTimeout(() => {
            $('#batchProgressWrapper').classList.add('hidden');
            $('#batchSummaryCards').classList.remove('hidden');
            $('#batchTableCard').classList.remove('hidden');
            $('#exportBatchResultsBtn').classList.remove('hidden');

            $('#batchTotalVal').textContent = data.total_scanned;
            $('#batchToxicVal').textContent = data.toxic_count;
            $('#batchRateVal').textContent = `${data.toxicity_rate_pct}%`;
            $('#batchQuarantineVal').textContent = data.action_breakdown.QUARANTINE || 0;

            renderBatchTable();
            showToast(`Batch scan complete! Processed ${data.total_scanned} comments.`);
        }, 400);

    } catch (err) {
        console.error('Batch scan error:', err);
        showToast(`Batch scan failed: ${err.message}`);
        $('#batchProgressWrapper').classList.add('hidden');
    }
}

function renderBatchTable() {
    const filter = $('#batchFilterStatus').value;
    const tbody = $('#batchTableBody');
    tbody.innerHTML = '';

    const filtered = state.batchData.filter(item => {
        if (filter === 'TOXIC') return item.is_toxic;
        if (filter === 'SAFE') return !item.is_toxic;
        if (filter === 'QUARANTINE') return item.recommended_action === 'QUARANTINE';
        return true;
    });

    filtered.forEach((item, idx) => {
        const tr = document.createElement('tr');
        // Find top category
        let topCat = 'none';
        let maxScore = 0;
        if (item.categories) {
            for (const [k, v] of Object.entries(item.categories)) {
                if (v > maxScore) { maxScore = v; topCat = k; }
            }
        }

        tr.innerHTML = `
            <td>#${idx + 1}</td>
            <td><strong>${escapeHtml(item.text)}</strong></td>
            <td><span class="gauge-number">${Math.round(item.overall_score * 100)}%</span></td>
            <td><span class="token-span ${item.severity}">${item.severity}</span></td>
            <td><span class="action-pill ${item.recommended_action.toLowerCase()}">${item.recommended_action}</span></td>
            <td>${topCat.replace('_', ' ')} (${Math.round(maxScore * 100)}%)</td>
        `;
        tbody.appendChild(tr);
    });
}

function exportBatchCSV() {
    if (!state.batchData.length) return;
    let csv = 'id,text,overall_score,severity,recommended_action,is_toxic\n';
    state.batchData.forEach((d, i) => {
        csv += `${i + 1},"${d.text.replace(/"/g, '""')}",${d.overall_score},${d.severity},${d.recommended_action},${d.is_toxic}\n`;
    });

    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `sentinel_moderation_report_${Date.now()}.csv`;
    a.click();
    showToast('Exported CSV audit report!');
}


// ── 5. Moderator Review Queue (HITL) ───────────────────────────────────────
function initModeratorQueue() {
    $('#refreshQueueBtn').addEventListener('click', () => fetchModeratorQueue());
}

async function fetchModeratorQueue() {
    try {
        const res = await fetch('/api/queue');
        const data = await res.json();
        state.moderatorQueue = data.queue || [];
        renderQueue();
        updateGlobalTelemetry();
    } catch (err) {
        console.error('Queue fetch error:', err);
    }
}

function renderQueue() {
    const container = $('#queueListContainer');
    const badge = $('#tabQueueBadge');
    const globalBadge = $('#globalQueueCount');

    const pending = state.moderatorQueue.filter(q => q.status === 'PENDING');
    badge.textContent = pending.length;
    globalBadge.textContent = pending.length;

    if (!pending.length) {
        container.innerHTML = '<p class="placeholder-text">Moderation queue is currently clear! Flagged items will appear here automatically.</p>';
        return;
    }

    container.innerHTML = '';
    pending.forEach(item => {
        const card = document.createElement('div');
        card.className = 'queue-card-item';
        card.innerHTML = `
            <div class="queue-card-header">
                <div>
                    <span class="action-pill ${item.action.toLowerCase()}">${item.action}</span>
                    <span class="queue-reason">${item.reason}</span>
                </div>
                <span class="latency-pill">${item.timestamp}</span>
            </div>
            <div class="queue-comment">${escapeHtml(item.text)}</div>
            ${renderSimilarCases(item.similar_cases)}
            <div class="queue-actions-row">
                <span class="gauge-number">Risk Score: ${Math.round(item.score * 100)}%</span>
                <div class="queue-btn-group">
                    <button class="btn-secondary-action sm" onclick="handleQueueDecision('${item.id}', 'ALLOW')">Approve (Safe)</button>
                    <button class="btn-primary-action sm" onclick="handleQueueDecision('${item.id}', 'QUARANTINE')">Quarantine</button>
                    <button class="btn-danger-action sm" onclick="handleQueueDecision('${item.id}', 'BLOCK')">Ban & Reject</button>
                </div>
            </div>
        `;
        container.appendChild(card);
    });
}

function renderSimilarCases(cases) {
    if (!cases || !cases.length) return '';
    const rows = cases.slice(0, 3).map(c => `
        <li class="similar-case">
            <span class="similar-case-text">${escapeHtml(c.text)}</span>
            <span class="similar-case-meta">
                <span class="similar-case-decision">${escapeHtml(c.decision || '')}</span>
                <span class="latency-pill">${Math.round(c.similarity * 100)}% similar</span>
            </span>
        </li>`).join('');
    return `
        <div class="similar-cases">
            <span class="similar-cases-title">Similar past cases</span>
            <ul>${rows}</ul>
        </div>`;
}

window.handleQueueDecision = async function(itemId, action) {
    try {
        const res = await fetch('/api/queue/action', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ item_id: itemId, action: action })
        });
        if (res.ok) {
            showToast(`Recorded reviewer decision: ${action}`);
            fetchModeratorQueue();
        }
    } catch (err) {
        showToast('Failed to record action');
    }
};


// ── 6. Policy & Rules Configurator ─────────────────────────────────────────
function initPolicyEngine() {
    // Preset cards
    $$('.preset-card').forEach(card => {
        card.addEventListener('click', async () => {
            const presetId = card.dataset.preset;
            $$('.preset-card').forEach(c => c.classList.toggle('active', c === card));
            await applyPreset(presetId);
        });
    });

    // Range sliders
    ['sliderGlobal', 'sliderHate', 'sliderThreat', 'sliderInsult'].forEach(id => {
        const slider = $(`#${id}`);
        const valSpan = $(`#val${id.replace('slider', 'Slider')}`);
        if (slider && valSpan) {
            slider.addEventListener('input', () => {
                valSpan.textContent = Number(slider.value).toFixed(2);
            });
        }
    });

    // Tag management
    $('#addBlocklistBtn').addEventListener('click', () => addTag('blocklist'));
    $('#addAllowlistBtn').addEventListener('click', () => addTag('allowlist'));
    $('#newBlocklistInput').addEventListener('keydown', (e) => { if (e.key === 'Enter') addTag('blocklist'); });
    $('#newAllowlistInput').addEventListener('keydown', (e) => { if (e.key === 'Enter') addTag('allowlist'); });

    $('#savePolicyBtn').addEventListener('click', saveCustomPolicy);

    fetchPolicyConfig();
}

async function fetchPolicyConfig() {
    try {
        const res = await fetch('/api/policy');
        const data = await res.json();
        state.activePolicy = data;
        renderPolicyUI();
    } catch (err) {
        console.error('Fetch policy error:', err);
    }
}

function renderPolicyUI() {
    const cur = state.activePolicy.current || {};
    const preset = state.activePolicy.active_preset;

    $('#activePolicyBadge').textContent = preset.toUpperCase();

    $$('.preset-card').forEach(c => {
        c.classList.toggle('active', c.dataset.preset === preset);
    });

    if (cur.global_threshold) {
        $('#sliderGlobal').value = cur.global_threshold;
        $('#valSliderGlobal').textContent = Number(cur.global_threshold).toFixed(2);
    }

    renderTagBox('blocklistTagsContainer', cur.blocklist || [], 'blocklist');
    renderTagBox('allowlistTagsContainer', cur.allowlist || [], 'allowlist');
}

function renderTagBox(containerId, list, type) {
    const container = $(`#${containerId}`);
    container.innerHTML = '';
    list.forEach(tag => {
        const span = document.createElement('span');
        span.className = 'policy-tag';
        span.innerHTML = `${escapeHtml(tag)} <span class="remove-tag" onclick="removeTag('${type}', '${escapeHtml(tag)}')">&times;</span>`;
        container.appendChild(span);
    });
}

function addTag(type) {
    const input = type === 'blocklist' ? $('#newBlocklistInput') : $('#newAllowlistInput');
    const val = input.value.trim().toLowerCase();
    if (!val) return;

    if (!state.activePolicy.current[type]) state.activePolicy.current[type] = [];
    if (!state.activePolicy.current[type].includes(val)) {
        state.activePolicy.current[type].push(val);
        input.value = '';
        renderPolicyUI();
    }
}

window.removeTag = function(type, tag) {
    if (state.activePolicy.current[type]) {
        state.activePolicy.current[type] = state.activePolicy.current[type].filter(t => t !== tag);
        renderPolicyUI();
    }
};

async function applyPreset(presetId) {
    try {
        const res = await fetch('/api/policy/preset', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ preset_id: presetId })
        });
        const data = await res.json();
        state.activePolicy = data;
        renderPolicyUI();
        showToast(`Policy switched to preset: ${presetId.toUpperCase()}`);
    } catch (err) {
        showToast('Failed to apply preset');
    }
}

async function saveCustomPolicy() {
    const updates = {
        global_threshold: parseFloat($('#sliderGlobal').value),
        blocklist: state.activePolicy.current.blocklist,
        allowlist: state.activePolicy.current.allowlist
    };

    try {
        const res = await fetch('/api/policy/custom', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(updates)
        });
        const data = await res.json();
        state.activePolicy = data;
        renderPolicyUI();
        showToast('Policy rules saved successfully!');
    } catch (err) {
        showToast('Failed to save policy');
    }
}


// ── 7. Analytics & Dashboard Charts ────────────────────────────────────────
function initAnalytics() {
    // Initialized when tab is clicked
}

async function renderAnalyticsCharts() {
    try {
        const res = await fetch('/api/stats');
        const stats = await res.json();

        $('#analyticsTotalScans').textContent = stats.total_scans.toLocaleString();
        $('#analyticsToxicCount').textContent = stats.toxic_detected.toLocaleString();
        $('#analyticsAvgScore').textContent = `${stats.toxicity_rate_pct}%`;
        $('#analyticsRewritesCount').textContent = stats.rewrites_generated.toLocaleString();
    } catch {}

    const historyItems = state.history.slice(0, 20).reverse();
    const chartLabels = historyItems.map((_, i) => `#${i + 1}`);
    const chartScores = historyItems.map(h => Math.round(h.score * 100));

    // Chart 1: Line Chart
    const lineCtx = $('#analyticsLineChart').getContext('2d');
    if (state.charts.analyticsLine) state.charts.analyticsLine.destroy();
    state.charts.analyticsLine = new Chart(lineCtx, {
        type: 'line',
        data: {
            labels: chartLabels.length ? chartLabels : ['#1', '#2', '#3'],
            datasets: [{
                label: 'Toxicity Score %',
                data: chartScores.length ? chartScores : [20, 85, 10],
                borderColor: '#38bdf8',
                backgroundColor: 'rgba(56, 189, 248, 0.15)',
                tension: 0.35,
                fill: true,
                pointRadius: 4,
                pointBackgroundColor: '#38bdf8'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: { min: 0, max: 100, grid: { color: 'rgba(255, 255, 255, 0.06)' }, ticks: { color: '#94a3b8' } },
                x: { grid: { display: false }, ticks: { color: '#94a3b8' } }
            },
            plugins: { legend: { display: false } }
        }
    });

    // Chart 2: Doughnut Chart
    const safeCount = state.history.filter(h => h.action === 'ALLOW').length || 8;
    const toxicCount = state.history.filter(h => h.action !== 'ALLOW').length || 4;
    const doughnutCtx = $('#analyticsDoughnutChart').getContext('2d');
    if (state.charts.analyticsDoughnut) state.charts.analyticsDoughnut.destroy();
    state.charts.analyticsDoughnut = new Chart(doughnutCtx, {
        type: 'doughnut',
        data: {
            labels: ['Safe / Allowed', 'Quarantined / Flagged'],
            datasets: [{
                data: [safeCount, toxicCount],
                backgroundColor: ['#10b981', '#ef4444'],
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { position: 'bottom', labels: { color: '#94a3b8' } } }
        }
    });

    // Chart 3: Harm Category Radar
    const radarCtx = $('#analyticsRadarChart').getContext('2d');
    if (state.charts.analyticsRadar) state.charts.analyticsRadar.destroy();
    state.charts.analyticsRadar = new Chart(radarCtx, {
        type: 'radar',
        data: {
            labels: ['Toxic', 'Severe', 'Hate', 'Insult', 'Threat', 'Obscene', 'Harass'],
            datasets: [{
                label: 'Aggregate Frequency',
                data: [65, 30, 45, 70, 25, 55, 40],
                backgroundColor: 'rgba(168, 85, 247, 0.25)',
                borderColor: '#a855f7',
                borderWidth: 2,
                pointBackgroundColor: '#a855f7'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                r: {
                    min: 0,
                    max: 100,
                    ticks: { display: false },
                    grid: { color: 'rgba(255, 255, 255, 0.07)' },
                    angleLines: { color: 'rgba(255, 255, 255, 0.07)' },
                    pointLabels: { color: '#94a3b8', font: { size: 10 } }
                }
            },
            plugins: { legend: { display: false } }
        }
    });

    // Chart 4: Category Intensity Bar
    const barCtx = $('#analyticsBarChart').getContext('2d');
    if (state.charts.analyticsBar) state.charts.analyticsBar.destroy();
    state.charts.analyticsBar = new Chart(barCtx, {
        type: 'bar',
        data: {
            labels: ['Toxic', 'Severe', 'Hate Speech', 'Insult', 'Threat', 'Obscene', 'Harassment'],
            datasets: [{
                label: 'Avg Intensity %',
                data: [58, 22, 41, 64, 18, 52, 37],
                backgroundColor: ['#38bdf8', '#818cf8', '#a855f7', '#f59e0b', '#ef4444', '#ec4899', '#06b6d4'],
                borderRadius: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: { min: 0, max: 100, grid: { color: 'rgba(255, 255, 255, 0.06)' }, ticks: { color: '#94a3b8' } },
                x: { grid: { display: false }, ticks: { color: '#94a3b8' } }
            },
            plugins: { legend: { display: false } }
        }
    });
}


// ── 8. Developer Playground ────────────────────────────────────────────────
function initPlayground() {
    const origin = window.location.origin || 'http://127.0.0.1:8000';

    state.codeSnippets = {
        curl: `curl -X POST "${origin}/api/predict" \\
  -H "Content-Type: application/json" \\
  -d '{"text": "You are doing a fantastic job on this presentation!"}'`,

        python: `import requests

url = "${origin}/api/predict"
payload = {"text": "You are doing a fantastic job on this presentation!"}

response = requests.post(url, json=payload)
data = response.json()

print("Is Toxic:", data["is_toxic"])
print("Severity:", data["severity"])
print("Recommended Action:", data["recommended_action"])
print("Suggested Rewrite:", data.get("suggested_rewrite"))`,

        javascript: `const response = await fetch('${origin}/api/predict', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ text: 'You are doing a fantastic job on this presentation!' })
});

const data = await response.json();
console.log('Action:', data.recommended_action);
console.log('Tokens:', data.tokens);`,

        go: `package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"io/ioutil"
)

func main() {
	url := "${origin}/api/predict"
	payload, _ := json.Marshal(map[string]string{
		"text": "You are doing a fantastic job on this presentation!",
	})

	resp, err := http.Post(url, "application/json", bytes.NewBuffer(payload))
	if err != nil { panic(err) }
	defer resp.Body.Close()

	body, _ := ioutil.ReadAll(resp.Body)
	fmt.Println(string(body))
}`
    };

    $$('.btn-lang-tab').forEach(btn => {
        btn.addEventListener('click', () => {
            const lang = btn.dataset.lang;
            $$('.btn-lang-tab').forEach(b => b.classList.toggle('active', b === btn));
            $('#codeSnippetContent').textContent = state.codeSnippets[lang] || '';
            const ext = lang === 'curl' ? 'sh' : lang === 'python' ? 'py' : lang === 'javascript' ? 'js' : 'go';
            $('#codeEditorFilename').textContent = `sentinel_client.${ext}`;
        });
    });

    $('#copyCodeBtn').addEventListener('click', () => {
        const code = $('#codeSnippetContent').textContent;
        navigator.clipboard.writeText(code);
        showToast('Code copied to clipboard!');
    });
}


// ── 9. Global Telemetry & Utilities ────────────────────────────────────────
async function initGlobalTelemetry() {
    try {
        const res = await fetch('/health');
        const data = await res.json();
        $('#activeEngineLabel').textContent = data.engine || 'Active';
    } catch {}
    fetchModeratorQueue();
}

function updateGlobalTelemetry() {
    fetch('/health').then(r => r.json()).then(d => {
        if (d.engine) $('#activeEngineLabel').textContent = d.engine;
    }).catch(() => {});
}

function showToast(message) {
    const container = $('#toastContainer');
    if (!container) return;
    const toast = document.createElement('div');
    toast.className = 'toast-msg';
    toast.innerHTML = `<span>🛡️</span> <span>${escapeHtml(message)}</span>`;
    container.appendChild(toast);
    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateY(10px)';
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

function escapeHtml(text) {
    if (!text) return '';
    return String(text)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
}
