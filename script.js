document.addEventListener('DOMContentLoaded', () => {
    const isStaticHost = window.location.protocol === 'file:' || window.location.hostname.endsWith('github.io');
    const API_BASE = window.location.protocol === 'file:' ? 'http://localhost:8000' : '';
    const fileInput = document.getElementById('csvFileInput');
    const demoBtn = document.getElementById('demoBtn');
    const exportBtn = document.getElementById('exportBtn');
    exportBtn.setAttribute('download', 'customer_rfm_segments.csv');
    const cleaningBanner = document.getElementById('cleaningBanner');
    const statsGrid = document.getElementById('statsGrid');
    const chartsSection = document.getElementById('chartsSection');
    const profilesSection = document.getElementById('profilesSection');

    let segmentChartInstance = null;
    let secondaryChartInstance = null;
    let elbowChartInstance = null;
    let silhouetteChartInstance = null;
    let activeBlobUrl = null;

    function setExportTarget(csvString) {
        if (activeBlobUrl) {
            URL.revokeObjectURL(activeBlobUrl);
            activeBlobUrl = null;
        }
        if (csvString) {
            const blob = new Blob([csvString], { type: 'text/csv;charset=utf-8;' });
            activeBlobUrl = URL.createObjectURL(blob);
            exportBtn.href = activeBlobUrl;
        } else {
            exportBtn.href = isStaticHost ? 'dim_customers_rfm.csv' : `${API_BASE}/api/export-segments`;
        }
    }

    setExportTarget(null);

    async function analyzeCsvInBrowser(file) {
        if (!window.SegmentsClientEngine) {
            throw new Error('Client-side CSV engine failed to load. Please refresh the page.');
        }
        const text = await file.text();
        return window.SegmentsClientEngine.analyzeCsvText(text);
    }

    demoBtn.addEventListener('click', async () => {
        demoBtn.disabled = true;
        demoBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Running RFM Pipeline...';
        try {
            let result = null;
            if (!window.location.hostname.endsWith('github.io')) {
                try {
                    const response = await fetch(`${API_BASE}/api/demo`);
                    const contentType = response.headers.get('content-type') || '';
                    if (response.ok && contentType.includes('application/json')) {
                        result = await response.json();
                    }
                } catch (_) {
                    // Fall back to precomputed static demo JSON when FastAPI backend is unavailable
                }
            }
            if (!result) {
                const staticResp = await fetch('demo_results.json');
                if (!staticResp.ok) {
                    throw new Error('Could not load demo results from backend or static fallback.');
                }
                result = await staticResp.json();
            }
            setExportTarget(null);
            document.querySelector('.upload-content h3').innerText = 'ecommerce_transactions.csv (Built-in Demo)';
            document.querySelector('.upload-content i').className = 'fa-solid fa-file-csv';
            displayResults(result);
        } catch (err) {
            alert('Error running demo: ' + err.message);
        } finally {
            demoBtn.disabled = false;
            demoBtn.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> Load E-Commerce RFM Demo';
        }
    });

    fileInput.addEventListener('change', async function (e) {
        const file = e.target.files[0];
        if (!file) return;

        document.querySelector('.upload-content h3').innerText = 'Running Cleaning & K-Means Segmentation...';
        document.querySelector('.upload-content i').className = 'fa-solid fa-spinner fa-spin';

        try {
            if (!file.name.toLowerCase().endsWith('.csv')) {
                throw new Error('Invalid file type. Please upload a CSV.');
            }

            let result = null;
            let ranInBrowser = false;

            if (!window.location.hostname.endsWith('github.io')) {
                const formData = new FormData();
                formData.append('file', file);
                try {
                    const response = await fetch(`${API_BASE}/process`, {
                        method: 'POST',
                        body: formData,
                    });
                    const contentType = response.headers.get('content-type') || '';
                    if (contentType.includes('application/json')) {
                        if (!response.ok) {
                            const errorData = await response.json();
                            throw new Error(errorData.detail || 'Analysis failed');
                        }
                        result = await response.json();
                    }
                } catch (networkOrValidationErr) {
                    // Propagate real backend 4xx/5xx validation errors; fall back to browser engine only if backend is absent
                    if (networkOrValidationErr && networkOrValidationErr.name !== 'TypeError') {
                        throw networkOrValidationErr;
                    }
                }
            }

            if (!result) {
                result = await analyzeCsvInBrowser(file);
                ranInBrowser = true;
            }

            setExportTarget(ranInBrowser ? (result.exportCsv || null) : null);
            document.querySelector('.upload-content h3').innerText = ranInBrowser
                ? `${file.name} (In-Browser Engine)`
                : file.name;
            document.querySelector('.upload-content i').className = 'fa-solid fa-file-csv';
            displayResults(result);
        } catch (err) {
            alert('Error processing data: ' + err.message);
            document.querySelector('.upload-content h3').innerText = 'Upload Customer or Transaction CSV Data';
            document.querySelector('.upload-content i').className = 'fa-solid fa-cloud-arrow-up';
        } finally {
            fileInput.value = '';
        }
    });

    function displayResults(data) {
        cleaningBanner.style.display = 'flex';
        statsGrid.style.display = 'grid';
        chartsSection.style.display = 'grid';
        profilesSection.style.display = 'block';

        if (data.mode === 'rfm') {
            exportBtn.style.display = 'inline-flex';
            const c = data.cleaning;
            if (data.sourceType === 'customer_rfm_presegmented') {
                cleaningBanner.innerHTML = `
                    <div class="cleaning-pill"><i class="fa-solid fa-broom"></i> <strong>Customer RFM Table:</strong> ${c.initial_rows.toLocaleString()} → ${c.final_rows.toLocaleString()} customers (${c.retention_rate_pct}% valid)</div>
                    <div class="cleaning-pill"><i class="fa-solid fa-filter"></i> Removed: ${c.missing_customer_id_removed} missing IDs, ${c.invalid_rfm_rows_removed} invalid RFM, ${c.duplicate_rows_removed} duplicates</div>
                    <div class="cleaning-pill"><i class="fa-solid fa-layer-group"></i> Pre-Segmented RFM: Preserved existing Segment labels (${c.outliers_flagged} flagged outliers)</div>
                `;
            } else if (data.sourceType === 'customer_rfm') {
                cleaningBanner.innerHTML = `
                    <div class="cleaning-pill"><i class="fa-solid fa-broom"></i> <strong>Customer RFM Input:</strong> ${c.initial_rows.toLocaleString()} → ${c.final_rows.toLocaleString()} customers (${c.retention_rate_pct}% valid)</div>
                    <div class="cleaning-pill"><i class="fa-solid fa-filter"></i> Removed: ${c.missing_customer_id_removed} missing IDs, ${c.invalid_rfm_rows_removed} invalid RFM, ${c.duplicate_rows_removed} duplicates</div>
                    <div class="cleaning-pill"><i class="fa-solid fa-shapes"></i> Clustering: log1p + StandardScaler + K-Means (k=${data.stats.optimalK})</div>
                `;
            } else {
                cleaningBanner.innerHTML = `
                    <div class="cleaning-pill"><i class="fa-solid fa-broom"></i> <strong>Pandas Cleaning:</strong> ${c.initial_rows.toLocaleString()} raw → ${c.final_rows.toLocaleString()} clean rows (${c.retention_rate_pct}% retained)</div>
                    <div class="cleaning-pill"><i class="fa-solid fa-filter"></i> Removed: ${c.missing_customer_id_removed} missing IDs, ${c.cancelled_or_nonpositive_qty_removed} cancelled, ${c.duplicate_rows_removed} duplicates</div>
                    <div class="cleaning-pill"><i class="fa-solid fa-shield-halved"></i> Capped outliers (p99): ${c.outliers_capped_quantity} qty, ${c.outliers_capped_unit_price} price</div>
                `;
            }

            setKPI(1, 'Total Customers', data.stats.totalCustomers.toLocaleString());
            setKPI(2, 'Total Cleaned Revenue', '$' + data.stats.totalRevenue.toLocaleString(undefined, { maximumFractionDigits: 0 }));
            setKPI(3, 'Avg Purchase Frequency', data.stats.avgFrequency + ' orders');
            setKPI(4, 'Avg Lifetime Spend', '$' + data.stats.avgMonetary.toLocaleString(undefined, { maximumFractionDigits: 2 }));
            setKPI(5, `Silhouette Score (k=${data.stats.optimalK})`, data.stats.silhouetteScore ?? 'N/A');
        } else {
            exportBtn.style.display = 'none';
            const c = data.cleaning;
            cleaningBanner.innerHTML = `
                <div class="cleaning-pill"><i class="fa-solid fa-broom"></i> <strong>Telco Mode:</strong> ${c.initial_rows.toLocaleString()} → ${c.final_rows.toLocaleString()} rows (${c.duplicates_removed} duplicates removed)</div>
            `;
            setKPI(1, 'Total Customers', data.stats.totalCustomers.toLocaleString());
            setKPI(2, 'Churn Rate', data.stats.churnRate + '%');
            setKPI(3, 'Avg Tenure', data.stats.avgTenure + ' mo');
            setKPI(4, 'Avg Monthly Charge', '$' + data.stats.avgCharge);
            setKPI(5, `Silhouette Score (k=${data.stats.optimalK})`, data.stats.silhouetteScore ?? 'N/A');
        }

        renderSegmentChart(data.segments);
        renderSecondaryChart(data.secondaryChart);
        renderElbowAndSilhouette(data.kEvaluation || [], data.stats.optimalK);
        renderProfilesTable(data.profiles || [], data.mode);
        renderAudiencesAndCampaigns(data.profiles || [], data.mode);
    }

    function setKPI(idx, label, value) {
        document.getElementById(`kpiLabel${idx}`).innerText = label;
        document.getElementById(`kpiValue${idx}`).innerText = value;
    }

    function renderSegmentChart(segments) {
        const ctx = document.getElementById('segmentChart').getContext('2d');
        if (segmentChartInstance) segmentChartInstance.destroy();

        segmentChartInstance = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: Object.keys(segments),
                datasets: [{
                    data: Object.values(segments),
                    backgroundColor: [
                        'rgba(16, 185, 129, 0.88)',
                        'rgba(59, 130, 246, 0.88)',
                        'rgba(245, 158, 11, 0.88)',
                        'rgba(239, 68, 68, 0.88)',
                    ],
                    borderColor: 'rgba(30, 41, 59, 1)',
                    borderWidth: 3,
                    hoverOffset: 8,
                }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: '66%',
                plugins: {
                    legend: {
                        position: 'right',
                        labels: { color: '#fff1f2', font: { family: "'Outfit', sans-serif" } },
                    },
                },
            },
        });
    }

    function renderSecondaryChart(chartCfg) {
        document.getElementById('secondaryChartTitle').innerText = chartCfg.title;
        const ctx = document.getElementById('secondaryChart').getContext('2d');
        if (secondaryChartInstance) secondaryChartInstance.destroy();

        secondaryChartInstance = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: chartCfg.labels,
                datasets: [{
                    label: chartCfg.title,
                    data: chartCfg.values,
                    backgroundColor: 'rgba(245, 158, 11, 0.85)',
                    borderRadius: 6,
                }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    y: {
                        beginAtZero: true,
                        grid: { color: 'rgba(255, 255, 255, 0.08)' },
                        ticks: { color: '#fca5a5' },
                    },
                    x: {
                        grid: { display: false },
                        ticks: { color: '#fca5a5' },
                    },
                },
            },
        });
    }

    function renderElbowAndSilhouette(kEval, optimalK) {
        const elbowCtx = document.getElementById('elbowChart').getContext('2d');
        const silCtx = document.getElementById('silhouetteChart').getContext('2d');
        if (elbowChartInstance) elbowChartInstance.destroy();
        if (silhouetteChartInstance) silhouetteChartInstance.destroy();

        const labels = kEval.map(r => `k=${r.k}`);
        const inertias = kEval.map(r => r.inertia);
        const silhouettes = kEval.map(r => r.silhouette_score);

        elbowChartInstance = new Chart(elbowCtx, {
            type: 'line',
            data: {
                labels,
                datasets: [{
                    label: 'Inertia (WCSS)',
                    data: inertias,
                    borderColor: '#60a5fa',
                    backgroundColor: 'rgba(96, 165, 250, 0.2)',
                    tension: 0.25,
                    fill: true,
                    pointRadius: 4,
                }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { color: '#fff1f2' } } },
                scales: {
                    y: { grid: { color: 'rgba(255,255,255,0.08)' }, ticks: { color: '#fca5a5' } },
                    x: { grid: { display: false }, ticks: { color: '#fca5a5' } },
                },
            },
        });

        silhouetteChartInstance = new Chart(silCtx, {
            type: 'line',
            data: {
                labels,
                datasets: [{
                    label: `Silhouette Score (Optimal k=${optimalK})`,
                    data: silhouettes,
                    borderColor: '#4ade80',
                    backgroundColor: 'rgba(74, 222, 128, 0.2)',
                    tension: 0.25,
                    fill: true,
                    pointRadius: 5,
                }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { color: '#fff1f2' } } },
                scales: {
                    y: { grid: { color: 'rgba(255,255,255,0.08)' }, ticks: { color: '#fca5a5' } },
                    x: { grid: { display: false }, ticks: { color: '#fca5a5' } },
                },
            },
        });
    }

    function renderProfilesTable(profiles, mode) {
        const thead = document.querySelector('#profilesTable thead');
        const tbody = document.querySelector('#profilesTable tbody');

        if (mode === 'rfm') {
            thead.innerHTML = `<tr>
                <th>Segment</th><th>Customers</th><th>Share</th><th>Total Revenue</th>
                <th>Rev Share</th><th>Avg Recency</th><th>Avg Freq</th><th>Avg Spend</th><th>Recommended Action</th>
            </tr>`;
            tbody.innerHTML = profiles.map(p => `<tr>
                <td><strong>${p.Segment}</strong></td>
                <td>${Number(p.CustomerCount).toLocaleString()}</td>
                <td>${p.CustomerSharePct}%</td>
                <td>$${Number(p.TotalRevenue).toLocaleString(undefined, { maximumFractionDigits: 0 })}</td>
                <td>${p.RevenueSharePct}%</td>
                <td>${p.AvgRecencyDays} d</td>
                <td>${p.AvgFrequency}</td>
                <td>$${Number(p.AvgMonetary).toLocaleString(undefined, { maximumFractionDigits: 2 })}</td>
                <td>${p.RecommendedAction}</td>
            </tr>`).join('');
        } else {
            thead.innerHTML = `<tr>
                <th>Segment</th><th>Customers</th><th>Share</th><th>Avg Tenure</th><th>Avg Charge</th><th>Churn Rate</th><th>Recommended Action</th>
            </tr>`;
            tbody.innerHTML = profiles.map(p => `<tr>
                <td><strong>${p.Segment}</strong></td>
                <td>${Number(p.CustomerCount).toLocaleString()}</td>
                <td>${p.CustomerSharePct}%</td>
                <td>${p.AvgTenure} mo</td>
                <td>$${p.AvgMonthlyCharge}</td>
                <td>${p.ChurnRatePct}%</td>
                <td>${p.RecommendedAction}</td>
            </tr>`).join('');
        }
    }

    function renderAudiencesAndCampaigns(profiles, mode) {
        const audContainer = document.getElementById('audiencesContainer');
        const campContainer = document.getElementById('campaignsContainer');
        document.getElementById('audiencesSubtitle').innerText = 'Live metrics computed from the latest clustering run:';
        document.getElementById('campaignsSubtitle').innerText = 'Recommended retention & growth plays mapped directly to each discovered cohort:';

        const cardClass = (name) => {
            if (name.includes('Champion')) return 'champions';
            if (name.includes('Loyal Customers')) return 'loyalists';
            if (name.includes('Potential')) return 'newcust';
            return 'atrisk';
        };

        audContainer.innerHTML = profiles.map(p => `
            <div class="segment-card ${cardClass(p.Segment)}">
                <i class="fa-solid fa-users-viewfinder"></i>
                <span>${p.Segment}</span>
                <strong>${Number(p.CustomerCount).toLocaleString()} (${p.CustomerSharePct}%)</strong>
                <small>${mode === 'rfm' ? `Avg Spend: $${Number(p.AvgMonetary).toLocaleString()} • Recency: ${p.AvgRecencyDays}d` : `Avg Tenure: ${p.AvgTenure} mo • Churn: ${p.ChurnRatePct}%`}</small>
            </div>
        `).join('');

        campContainer.innerHTML = profiles.map(p => `
            <div class="campaign-item glass-card">
                <i class="fa-solid fa-bullhorn"></i>
                <div>
                    <strong>${p.Segment} — ${p.BusinessGoal || 'Retention & Growth'}</strong>
                    <small>${p.RecommendedAction} (${p.PreferredChannel || 'Omnichannel'})</small>
                </div>
                <span class="badge badge-green">${p.CustomerSharePct}% Audience</span>
            </div>
        `).join('');
    }
});
