// Sentinel landing page — scroll animations + live mini demo. No dependencies.
(() => {
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    // ── Scroll progress bar ────────────────────────────────────────────────
    const progressFill = document.getElementById('scrollProgressFill');
    function updateProgress() {
        const doc = document.documentElement;
        const max = doc.scrollHeight - doc.clientHeight;
        const pct = max > 0 ? (doc.scrollTop / max) * 100 : 0;
        if (progressFill) progressFill.style.width = pct + '%';
    }

    // ── Hero parallax blobs ────────────────────────────────────────────────
    const blobs = document.querySelectorAll('.hero-blob');
    function updateParallax() {
        if (reduceMotion || !blobs.length) return;
        const y = window.scrollY;
        blobs.forEach((el, i) => {
            el.style.transform = `translate3d(0, ${y * (0.06 + i * 0.03)}px, 0)`;
        });
    }

    let ticking = false;
    window.addEventListener('scroll', () => {
        if (!ticking) {
            requestAnimationFrame(() => {
                updateProgress();
                updateParallax();
                ticking = false;
            });
            ticking = true;
        }
    }, { passive: true });
    updateProgress();

    // ── Count-up numbers ───────────────────────────────────────────────────
    function animateCount(el) {
        const target = parseFloat(el.dataset.count);
        const suffix = el.dataset.suffix || '';
        if (reduceMotion) { el.textContent = target + suffix; return; }
        const duration = 1100;
        const start = performance.now();
        function tick(now) {
            const p = Math.min((now - start) / duration, 1);
            const eased = 1 - Math.pow(1 - p, 3);
            el.textContent = Math.round(target * eased) + suffix;
            if (p < 1) requestAnimationFrame(tick);
        }
        requestAnimationFrame(tick);
    }

    // ── Steps connector line fill ──────────────────────────────────────────
    const stepsLineFill = document.getElementById('stepsLineFill');

    // ── IntersectionObserver: reveal + trigger counters/line ──────────────
    const io = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
            if (!entry.isIntersecting) return;
            entry.target.classList.add('is-visible');
            const counter = entry.target.querySelector('[data-count]');
            if (counter && !counter.dataset.done) {
                counter.dataset.done = '1';
                animateCount(counter);
            }
            if (entry.target.id === 'stepsTrack' && stepsLineFill) {
                stepsLineFill.style.width = '100%';
            }
            io.unobserve(entry.target);
        });
    }, { threshold: 0.2, rootMargin: '0px 0px -60px 0px' });

    document.querySelectorAll('[data-reveal]').forEach((el) => io.observe(el));
    const stepsTrack = document.getElementById('stepsTrack');
    if (stepsTrack) io.observe(stepsTrack);

    // ── 3D tilt on preset cards ────────────────────────────────────────────
    if (!reduceMotion) {
        document.querySelectorAll('.tilt-card').forEach((card) => {
            card.addEventListener('mousemove', (e) => {
                const r = card.getBoundingClientRect();
                const x = (e.clientX - r.left) / r.width - 0.5;
                const y = (e.clientY - r.top) / r.height - 0.5;
                card.style.transform = `perspective(700px) rotateX(${-y * 8}deg) rotateY(${x * 8}deg) translateY(-4px)`;
            });
            card.addEventListener('mouseleave', () => { card.style.transform = ''; });
        });
    }

    // ── Live mini demo (real /api/predict call) ────────────────────────────
    const demoBtn = document.getElementById('landingDemoBtn');
    const demoInput = document.getElementById('landingDemoInput');
    const demoResult = document.getElementById('landingDemoResult');

    const ACTION_CLASS = {
        ALLOW: 'safe', FLAG_FOR_REVIEW: 'review', QUARANTINE: 'danger', BLOCK: 'danger'
    };

    async function runDemo() {
        const text = (demoInput.value || '').trim();
        if (!text || !demoBtn) return;

        demoBtn.disabled = true;
        const btnText = demoBtn.querySelector('.btn-text');
        const btnLoading = demoBtn.querySelector('.btn-loading');
        if (btnText) btnText.classList.add('hidden');
        if (btnLoading) btnLoading.classList.remove('hidden');

        try {
            const res = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text }),
            });
            if (!res.ok) throw new Error('request failed');
            const data = await res.json();
            renderDemoResult(data);
        } catch (err) {
            demoResult.innerHTML = '<p class="placeholder-text">Could not reach the scanning engine. Try the full Studio instead.</p>';
        } finally {
            demoBtn.disabled = false;
            if (btnText) btnText.classList.remove('hidden');
            if (btnLoading) btnLoading.classList.add('hidden');
        }
    }

    const ACTION_LABEL = { ALLOW: 'Allowed', FLAG_FOR_REVIEW: 'Needs review', QUARANTINE: 'Quarantined', BLOCK: 'Blocked' };

    function renderDemoResult(data) {
        const pct = Math.round((data.overall_score || 0) * 100);
        const tone = ACTION_CLASS[data.recommended_action] || 'safe';
        const top = (data.top_category || '').replace('_', ' ');
        demoResult.innerHTML = `
            <div class="demo-verdict-row">
                <span class="action-pill ${tone === 'danger' ? 'quarantine' : tone === 'review' ? 'flag' : 'allow'}">${ACTION_LABEL[data.recommended_action] || 'Allowed'}</span>
                <span class="latency-pill">${top} ${pct}% · ${Math.round(data.latency_ms || 0)} ms</span>
            </div>
            <div class="demo-score-track"><div class="demo-score-fill" style="width:${pct}%; background:${tone === 'danger' ? '#ef4444' : tone === 'review' ? '#f59e0b' : '#10b981'};"></div></div>
            <p class="demo-rewrite">${escapeHtml(data.action_reason || '')}</p>
            ${data.suggested_rewrite ? `<p class="demo-rewrite">Softer version: "${escapeHtml(data.suggested_rewrite)}"</p>` : ''}
        `;
    }

    // ── Real evaluation metrics for the stats strip ───────────────────────
    fetch('/api/model').then(r => (r.ok ? r.json() : Promise.reject())).then(m => {
        const values = {
            macro_auc: m.distilbert.macro_auc.toFixed(3),
            toxic_f1: m.distilbert.toxic.f1.toFixed(3),
            macro_f1: m.distilbert.macro_f1.toFixed(3),
            test_size: m.test_size.toLocaleString(),
        };
        document.querySelectorAll('[data-metric]').forEach(el => { el.textContent = values[el.dataset.metric]; });
    }).catch(() => {
        const strip = document.getElementById('stats');
        if (strip) strip.remove();
    });

    function escapeHtml(str) {
        const div = document.createElement('div');
        div.textContent = str;
        return div.innerHTML;
    }

    if (demoBtn) {
        demoBtn.addEventListener('click', runDemo);
        demoInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) runDemo();
        });
    }
})();
