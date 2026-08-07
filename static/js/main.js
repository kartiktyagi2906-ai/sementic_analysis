document.addEventListener('DOMContentLoaded', () => {
    // Tab switching logic
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            tabBtns.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));

            btn.classList.add('active');
            const target = btn.getAttribute('data-tab');
            document.getElementById(target).classList.add('active');

            if (target === 'benchmarks-tab') {
                fetchMetrics();
            }
        });
    });

    // Sample Text Handlers
    const sampleBtns = document.querySelectorAll('.sample-btn');
    const inputArea = document.getElementById('analyze-input');
    const analyzeBtn = document.getElementById('analyze-btn');

    sampleBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            inputArea.value = btn.getAttribute('data-sample');
            runAnalysis();
        });
    });

    analyzeBtn.addEventListener('click', runAnalysis);

    // Initialize Chart.js
    let emotionChart = null;

    function initEmotionChart(labels, data) {
        const ctx = document.getElementById('emotionChart').getContext('2d');
        if (emotionChart) {
            emotionChart.destroy();
        }

        emotionChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Emotion Confidence / Probability',
                    data: data,
                    backgroundColor: [
                        'rgba(56, 189, 248, 0.7)',
                        'rgba(192, 132, 252, 0.7)',
                        'rgba(248, 113, 113, 0.7)',
                        'rgba(251, 191, 36, 0.7)',
                        'rgba(244, 114, 182, 0.7)',
                        'rgba(74, 222, 128, 0.7)'
                    ],
                    borderColor: [
                        '#38bdf8', '#c084fc', '#f87171', '#fbbf24', '#f472b6', '#4ade80'
                    ],
                    borderWidth: 1.5,
                    borderRadius: 8
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false }
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 1.0,
                        ticks: { color: '#94a3b8' },
                        grid: { color: 'rgba(255, 255, 255, 0.05)' }
                    },
                    x: {
                        ticks: { color: '#f8fafc' },
                        grid: { display: false }
                    }
                }
            }
        });
    }

    async function runAnalysis() {
        const text = inputArea.value.trim();
        if (!text) return;

        analyzeBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Processing...';
        analyzeBtn.disabled = true;

        try {
            const res = await fetch('/api/analyze', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text })
            });

            const data = await res.json();
            if (res.ok) {
                updateOverview(data);
                updateModelMatrix(data.model_predictions);
                updateKeywords(data.semantics.keywords);
                updateEntities(data.semantics.entities);
                updatePreprocessing(data.preprocessing);
            } else {
                alert('Analysis Error: ' + (data.error || 'Unknown error'));
            }
        } catch (err) {
            console.error('Fetch error:', err);
            alert('Failed to connect to backend server.');
        } finally {
            analyzeBtn.innerHTML = '<i class="fa-solid fa-bolt"></i> Analyze Semantics & Emotion';
            analyzeBtn.disabled = false;
        }
    }

    function updateOverview(data) {
        const sentiment = data.semantics.sentiment;
        document.getElementById('sentiment-polarity-display').innerText = sentiment.polarity.toFixed(2);
        document.getElementById('sentiment-label-text').innerText = sentiment.sentiment_label;
        document.getElementById('sentiment-subjectivity-display').innerText = sentiment.subjectivity.toFixed(2);

        // Find primary emotion from models
        const preds = data.model_predictions;
        const topModel = preds.transformer_distilbert || preds.deep_neural_net || preds.logistic_regression;
        const primaryEmotion = topModel.predicted_emotion;
        const confidence = (topModel.confidence * 100).toFixed(1);

        document.getElementById('top-emotion-display').innerText = primaryEmotion;
        document.getElementById('emotion-confidence-text').innerText = `Confidence: ${confidence}%`;
        document.getElementById('keywords-count-display').innerText = data.semantics.keywords.length;

        // Render Chart using top model class probabilities
        const probs = topModel.probabilities || {};
        const labels = Object.keys(probs);
        const values = Object.values(probs);
        initEmotionChart(labels, values);
    }

    function updateModelMatrix(predictions) {
        const list = document.getElementById('model-matrix-list');
        list.innerHTML = '';

        for (const [modelKey, modelData] of Object.entries(predictions)) {
            const li = document.createElement('li');
            li.className = 'model-matrix-item';
            
            const cleanName = modelKey.replace('_', ' ');
            const emotion = modelData.predicted_emotion;
            const conf = (modelData.confidence * 100).toFixed(1);

            li.innerHTML = `
                <span class="model-name">${cleanName}</span>
                <div class="model-pred">
                    <span class="emotion-pill">${emotion}</span>
                    <span class="conf-pill">${conf}%</span>
                </div>
            `;
            list.appendChild(li);
        }
    }

    function updateKeywords(keywords) {
        const container = document.getElementById('keywords-container');
        container.innerHTML = '';

        if (!keywords || keywords.length === 0) {
            container.innerHTML = '<span class="placeholder-text">No significant keywords extracted.</span>';
            return;
        }

        keywords.forEach(kw => {
            const badge = document.createElement('span');
            badge.className = 'tag-badge';
            badge.innerHTML = `${kw.keyword} <span class="tag-score">(${kw.score})</span>`;
            container.appendChild(badge);
        });
    }

    function updateEntities(entities) {
        const container = document.getElementById('entities-container');
        container.innerHTML = '';

        if (!entities || entities.length === 0) {
            container.innerHTML = '<span class="placeholder-text">No named entities detected.</span>';
            return;
        }

        entities.forEach(ent => {
            const badge = document.createElement('span');
            badge.className = 'entity-badge';
            badge.innerHTML = `${ent.entity} <span class="entity-type">${ent.type}</span>`;
            container.appendChild(badge);
        });
    }

    function updatePreprocessing(prep) {
        document.getElementById('pipe-cleaned').innerText = prep.cleaned_text;

        const tokensDiv = document.getElementById('pipe-tokens');
        tokensDiv.innerHTML = prep.tokens.map(t => `<span class="tok-chip">${t}</span>`).join('');

        const nostopDiv = document.getElementById('pipe-nostop');
        nostopDiv.innerHTML = prep.tokens_no_stopwords.map(t => `<span class="tok-chip">${t}</span>`).join('');

        document.getElementById('pipe-porter').innerText = prep.porter_stems.join(', ');
        document.getElementById('pipe-snowball').innerText = prep.snowball_stems.join(', ');

        const lemmasDiv = document.getElementById('pipe-lemmas');
        lemmasDiv.innerHTML = prep.lemmas.map(t => `<span class="tok-chip">${t}</span>`).join('');
    }

    async function fetchMetrics() {
        try {
            const res = await fetch('/api/metrics');
            const data = await res.json();
            if (res.ok) {
                const tbody = document.getElementById('metrics-tbody');
                tbody.innerHTML = '';

                for (const [modelKey, m] of Object.entries(data.metrics)) {
                    const row = document.createElement('tr');
                    const isDL = modelKey.includes('deep') || modelKey.includes('transformer');
                    const typeBadge = isDL ? '<span class="live-badge" style="background:rgba(192,132,252,0.15);color:#c084fc;border-color:rgba(192,132,252,0.3)">Deep Learning</span>' : '<span class="live-badge">Machine Learning</span>';

                    row.innerHTML = `
                        <td style="font-weight:600; text-transform:capitalize;">${modelKey.replace('_', ' ')}</td>
                        <td>${(m.accuracy * 100).toFixed(2)}%</td>
                        <td>${(m.precision * 100).toFixed(2)}%</td>
                        <td>${(m.recall * 100).toFixed(2)}%</td>
                        <td>${(m.f1_score * 100).toFixed(2)}%</td>
                        <td>${typeBadge}</td>
                    `;
                    tbody.appendChild(row);
                }

                if (data.charts) {
                    document.getElementById('img-comparison').src = data.charts.comparison_plot + '?t=' + new Date().getTime();
                    document.getElementById('img-confusion').src = data.charts.confusion_matrices + '?t=' + new Date().getTime();
                }
            }
        } catch (err) {
            console.error('Failed to fetch benchmark metrics:', err);
        }
    }

    const refreshMetricsBtn = document.getElementById('fetch-metrics-btn');
    if (refreshMetricsBtn) {
        refreshMetricsBtn.addEventListener('click', fetchMetrics);
    }

    // Run initial analysis on page load
    runAnalysis();
});
