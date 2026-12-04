/**
 * Client-side CSV cleaning, RFM aggregation, K-Means clustering,
 * Elbow/Silhouette validation, and Telco segmentation engine.
 * Enables full CSV upload analysis on static hosts like GitHub Pages
 * without requiring the Python FastAPI backend.
 */
(function (globalScope) {
    'use strict';

    const REQUIRED_RFM_COLUMNS = ['InvoiceNo', 'InvoiceDate', 'CustomerID', 'Quantity', 'UnitPrice'];

    const SEGMENT_PLAYBOOK = {
        'Champions': {
            description: 'Most recent buyers with highest purchase frequency and top lifetime spend.',
            goal: 'Maximize retention, advocacy, and high-margin cross-selling.',
            recommendation: 'Enroll in VIP loyalty tier, offer early product access, referral incentives, and concierge support — avoid unnecessary discounting.',
            channel: 'Email + Mobile Push + VIP Portal',
        },
        'Loyal Customers': {
            description: 'Consistent repeat buyers with strong spend and healthy purchase cadence.',
            goal: 'Increase average order value (AOV) and upgrade to Champions.',
            recommendation: 'Run personalized bundle upsells, tiered points milestones, and subscription/auto-replenish offers.',
            channel: 'Email + In-App Recommendations',
        },
        'Potential Loyalists': {
            description: 'Recent or newer customers with moderate spend but low repeat frequency so far.',
            goal: 'Convert first/second-time buyers into habitual repeat shoppers.',
            recommendation: 'Trigger 14-day post-purchase onboarding flow, second-order incentive voucher, and category discovery emails.',
            channel: 'Email + Retargeting Ads',
        },
        'At Risk / Hibernating': {
            description: 'Long time since last purchase, low order frequency, and declining spend.',
            goal: 'Win back recoverable revenue and diagnose churn drivers.',
            recommendation: 'Launch automated win-back campaign with time-limited offer, feedback survey, and highlight new arrivals in past preferred category.',
            channel: 'Automated Win-Back Email + SMS',
        },
    };

    function roundTo(value, digits) {
        const factor = Math.pow(10, digits);
        return Math.round((value + Number.EPSILON) * factor) / factor;
    }

    function parseCsvText(text) {
        const cleanText = String(text || '').replace(/^\uFEFF/, '');
        const rows = [];
        let currentRow = [];
        let field = '';
        let inQuotes = false;

        for (let i = 0; i < cleanText.length; i++) {
            const ch = cleanText[i];
            if (inQuotes) {
                if (ch === '"') {
                    if (cleanText[i + 1] === '"') {
                        field += '"';
                        i++;
                    } else {
                        inQuotes = false;
                    }
                } else {
                    field += ch;
                }
            } else if (ch === '"') {
                inQuotes = true;
            } else if (ch === ',') {
                currentRow.push(field);
                field = '';
            } else if (ch === '\r') {
                if (cleanText[i + 1] === '\n') i++;
                currentRow.push(field);
                rows.push(currentRow);
                currentRow = [];
                field = '';
            } else if (ch === '\n') {
                currentRow.push(field);
                rows.push(currentRow);
                currentRow = [];
                field = '';
            } else {
                field += ch;
            }
        }
        if (field.length > 0 || currentRow.length > 0) {
            currentRow.push(field);
            rows.push(currentRow);
        }

        const nonEmptyRows = rows.filter(r => r.some(cell => cell.trim() !== ''));
        if (nonEmptyRows.length < 2) {
            throw new Error('The CSV file is empty.');
        }

        const headers = nonEmptyRows[0].map(h => h.trim());
        const records = [];
        for (let r = 1; r < nonEmptyRows.length; r++) {
            const rowVals = nonEmptyRows[r];
            const obj = {};
            for (let c = 0; c < headers.length; c++) {
                obj[headers[c]] = rowVals[c] !== undefined ? rowVals[c] : '';
            }
            records.push(obj);
        }
        return { headers, records };
    }

    function pickColumn(headerSet, candidates) {
        for (const name of candidates) {
            if (headerSet.has(name)) return name;
        }
        return null;
    }

    function detectSchema(headers) {
        const headerSet = new Set(headers);
        if (REQUIRED_RFM_COLUMNS.every(col => headerSet.has(col))) {
            return 'rfm_transactions';
        }
        if (
            pickColumn(headerSet, ['CustomerID', 'customerID']) &&
            pickColumn(headerSet, ['Recency', 'RecencyDays']) &&
            pickColumn(headerSet, ['Frequency', 'OrderCount']) &&
            pickColumn(headerSet, ['Monetary', 'LifetimeSpend'])
        ) {
            return 'rfm_customers';
        }
        if (headerSet.has('tenure') && headerSet.has('MonthlyCharges')) {
            return 'telco_churn';
        }
        throw new Error(
            'Unsupported CSV schema. Expected RFM transactions [InvoiceNo, InvoiceDate, CustomerID, Quantity, UnitPrice], ' +
            'customer RFM summary [CustomerID, Recency/RecencyDays, Frequency/OrderCount, Monetary/LifetimeSpend], ' +
            'or Telco columns [tenure, MonthlyCharges].'
        );
    }

    function parseNumber(val) {
        if (val === null || val === undefined) return NaN;
        const s = String(val).trim();
        if (!s || /^(nan|none|null|na)$/i.test(s)) return NaN;
        const num = Number(s);
        return Number.isFinite(num) ? num : NaN;
    }

    function parseDateMs(val) {
        if (val === null || val === undefined) return NaN;
        const s = String(val).trim();
        if (!s) return NaN;
        const ymdMatch = s.match(
            /^(\d{4})-(\d{1,2})-(\d{1,2})(?:[ T](\d{1,2}):(\d{1,2})(?::(\d{1,2}))?)?$/
        );
        if (ymdMatch) {
            const year = Number(ymdMatch[1]);
            const month = Number(ymdMatch[2]);
            const day = Number(ymdMatch[3]);
            const hour = Number(ymdMatch[4] || 0);
            const minute = Number(ymdMatch[5] || 0);
            const second = Number(ymdMatch[6] || 0);
            const dt = new Date(Date.UTC(year, month - 1, day, hour, minute, second));
            if (
                dt.getUTCFullYear() !== year ||
                dt.getUTCMonth() !== month - 1 ||
                dt.getUTCDate() !== day
            ) {
                return NaN;
            }
            return dt.getTime();
        }
        const ms = Date.parse(s);
        if (!Number.isFinite(ms)) return NaN;
        const parsed = new Date(ms);
        return Date.UTC(parsed.getFullYear(), parsed.getMonth(), parsed.getDate());
    }

    function formatIsoDate(ms) {
        if (!Number.isFinite(ms)) return '';
        return new Date(ms).toISOString().slice(0, 10);
    }

    function normalizeText(val, fallback) {
        const s = val === null || val === undefined ? '' : String(val).trim();
        if (!s || /^(nan|none|null)$/i.test(s)) return fallback;
        return s.replace(/\w\S*/g, w => w.charAt(0).toUpperCase() + w.slice(1).toLowerCase());
    }

    function isMissingId(val) {
        if (val === null || val === undefined) return true;
        const s = String(val).trim();
        return !s || /^(nan|none|null)$/i.test(s);
    }

    function quantile(values, q) {
        if (!values.length) return 0;
        const sorted = [...values].sort((a, b) => a - b);
        const pos = q * (sorted.length - 1);
        const lower = Math.floor(pos);
        const upper = Math.ceil(pos);
        if (lower === upper) return sorted[lower];
        return sorted[lower] + (sorted[upper] - sorted[lower]) * (pos - lower);
    }

    function median(values) {
        return quantile(values, 0.5);
    }

    function modeValue(arr, fallback) {
        if (!arr || !arr.length) return fallback;
        const counts = new Map();
        let best = arr[0];
        let bestCount = 0;
        for (const item of arr) {
            const cnt = (counts.get(item) || 0) + 1;
            counts.set(item, cnt);
            if (cnt > bestCount) {
                bestCount = cnt;
                best = item;
            }
        }
        return best || fallback;
    }

    function assignQuintiles(values, ascendingBetter) {
        const n = values.length;
        if (n <= 1) return new Array(n).fill(3);
        const q = Math.min(5, n);
        const indexed = values.map((v, idx) => ({ v, idx }));
        indexed.sort((a, b) => (a.v !== b.v ? a.v - b.v : a.idx - b.idx));
        const scores = new Array(n);
        for (let rank = 0; rank < n; rank++) {
            const bucket = Math.min(q - 1, Math.floor((rank * q) / n));
            scores[indexed[rank].idx] = ascendingBetter ? bucket + 1 : q - bucket;
        }
        return scores;
    }

    function createRng(seed) {
        let state = seed >>> 0;
        return function () {
            state = (state + 0x6D2B79F5) >>> 0;
            let t = Math.imul(state ^ (state >>> 15), 1 | state);
            t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
            return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
        };
    }

    function standardizeMatrix(matrix) {
        const n = matrix.length;
        const d = matrix[0].length;
        const means = new Array(d).fill(0);
        const stds = new Array(d).fill(0);

        for (let i = 0; i < n; i++) {
            for (let j = 0; j < d; j++) means[j] += matrix[i][j];
        }
        for (let j = 0; j < d; j++) means[j] /= n;

        for (let i = 0; i < n; i++) {
            for (let j = 0; j < d; j++) {
                const diff = matrix[i][j] - means[j];
                stds[j] += diff * diff;
            }
        }
        for (let j = 0; j < d; j++) {
            const s = Math.sqrt(stds[j] / n);
            stds[j] = s > 1e-12 ? s : 1.0;
        }

        const scaled = matrix.map(row => row.map((v, j) => (v - means[j]) / stds[j]));
        return { scaled, means, stds };
    }

    function sqDist(a, b) {
        let sum = 0;
        for (let j = 0; j < a.length; j++) {
            const diff = a[j] - b[j];
            sum += diff * diff;
        }
        return sum;
    }

    function fitKMeansSingle(X, k, rng) {
        const n = X.length;
        const d = X[0].length;
        const centroids = [];
        const chosen = new Set();

        // K-Means++ initialization
        const firstIdx = Math.floor(rng() * n);
        centroids.push([...X[firstIdx]]);
        chosen.add(firstIdx);

        const minDists = new Array(n).fill(Infinity);
        for (let c = 1; c < k; c++) {
            let totalDist = 0;
            const lastCentroid = centroids[c - 1];
            for (let i = 0; i < n; i++) {
                const dist = sqDist(X[i], lastCentroid);
                if (dist < minDists[i]) minDists[i] = dist;
                totalDist += minDists[i];
            }
            let nextIdx = 0;
            if (totalDist > 0) {
                let threshold = rng() * totalDist;
                for (let i = 0; i < n; i++) {
                    threshold -= minDists[i];
                    if (threshold <= 0) {
                        nextIdx = i;
                        break;
                    }
                }
            } else {
                for (let i = 0; i < n; i++) {
                    if (!chosen.has(i)) {
                        nextIdx = i;
                        break;
                    }
                }
            }
            chosen.add(nextIdx);
            centroids.push([...X[nextIdx]]);
        }

        const labels = new Array(n).fill(0);
        for (let iter = 0; iter < 100; iter++) {
            let changed = false;
            const counts = new Array(k).fill(0);
            const sums = Array.from({ length: k }, () => new Array(d).fill(0));
            const pointDists = new Array(n).fill(0);

            for (let i = 0; i < n; i++) {
                let bestC = 0;
                let bestD = Infinity;
                for (let c = 0; c < k; c++) {
                    const dist = sqDist(X[i], centroids[c]);
                    if (dist < bestD) {
                        bestD = dist;
                        bestC = c;
                    }
                }
                if (labels[i] !== bestC) {
                    labels[i] = bestC;
                    changed = true;
                }
                pointDists[i] = bestD;
                counts[bestC]++;
                for (let j = 0; j < d; j++) sums[bestC][j] += X[i][j];
            }

            // Recover empty clusters by picking farthest point
            for (let c = 0; c < k; c++) {
                if (counts[c] === 0) {
                    let farIdx = 0;
                    let maxD = -1;
                    for (let i = 0; i < n; i++) {
                        if (counts[labels[i]] > 1 && pointDists[i] > maxD) {
                            maxD = pointDists[i];
                            farIdx = i;
                        }
                    }
                    const oldC = labels[farIdx];
                    counts[oldC]--;
                    for (let j = 0; j < d; j++) {
                        sums[oldC][j] -= X[farIdx][j];
                        sums[c][j] += X[farIdx][j];
                    }
                    labels[farIdx] = c;
                    counts[c] = 1;
                    pointDists[farIdx] = 0;
                }
            }

            let maxShift = 0;
            for (let c = 0; c < k; c++) {
                for (let j = 0; j < d; j++) {
                    const nextVal = sums[c][j] / counts[c];
                    const shift = Math.abs(nextVal - centroids[c][j]);
                    if (shift > maxShift) maxShift = shift;
                    centroids[c][j] = nextVal;
                }
            }

            if (!changed && maxShift < 1e-6) break;
        }

        let inertia = 0;
        for (let i = 0; i < n; i++) {
            inertia += sqDist(X[i], centroids[labels[i]]);
        }
        return { labels, centroids, inertia };
    }

    function fitKMeans(X, k, nInit = 10, seed = 42) {
        const rng = createRng(seed);
        let best = null;
        for (let run = 0; run < nInit; run++) {
            const fit = fitKMeansSingle(X, k, rng);
            if (!best || fit.inertia < best.inertia) best = fit;
        }
        return best;
    }

    function computeSilhouetteScore(X, labels) {
        const n = X.length;
        const uniqueLabels = [...new Set(labels)];
        if (uniqueLabels.length < 2 || uniqueLabels.length >= n) return null;

        // Sample deterministically for very large customer counts to keep browser responsive
        let sampleX = X;
        let sampleLabels = labels;
        const MAX_SAMPLE = 1500;
        if (n > MAX_SAMPLE) {
            const step = n / MAX_SAMPLE;
            sampleX = [];
            sampleLabels = [];
            for (let i = 0; i < MAX_SAMPLE; i++) {
                const idx = Math.min(n - 1, Math.floor(i * step));
                sampleX.push(X[idx]);
                sampleLabels.push(labels[idx]);
            }
        }

        const m = sampleX.length;
        const labelToPos = new Map();
        const clusterCounts = [];
        const uniqueSampleLabels = [...new Set(sampleLabels)];
        if (uniqueSampleLabels.length < 2 || uniqueSampleLabels.length >= m) return null;

        uniqueSampleLabels.forEach((lbl, idx) => {
            labelToPos.set(lbl, idx);
            clusterCounts.push(0);
        });
        const mapped = sampleLabels.map(lbl => {
            const pos = labelToPos.get(lbl);
            clusterCounts[pos]++;
            return pos;
        });

        const numClusters = uniqueSampleLabels.length;
        let totalSil = 0;
        for (let i = 0; i < m; i++) {
            const ci = mapped[i];
            if (clusterCounts[ci] <= 1) continue;
            const distSums = new Float64Array(numClusters);
            for (let j = 0; j < m; j++) {
                if (i === j) continue;
                distSums[mapped[j]] += Math.sqrt(sqDist(sampleX[i], sampleX[j]));
            }
            const a = distSums[ci] / (clusterCounts[ci] - 1);
            let b = Infinity;
            for (let c = 0; c < numClusters; c++) {
                if (c === ci || clusterCounts[c] === 0) continue;
                const avg = distSums[c] / clusterCounts[c];
                if (avg < b) b = avg;
            }
            const denom = Math.max(a, b);
            if (denom > 0) totalSil += (b - a) / denom;
        }
        return roundTo(totalSil / m, 4);
    }

    function evaluateKRange(XScaled, kMin = 2, kMax = 10) {
        const n = XScaled.length;
        const maxFeasibleK = Math.min(kMax, n - 1);
        if (maxFeasibleK < kMin) return [];

        const evalRows = [];
        for (let k = kMin; k <= maxFeasibleK; k++) {
            const fit = fitKMeans(XScaled, k, 8, 42);
            const sil = computeSilhouetteScore(XScaled, fit.labels);
            evalRows.push({
                k,
                inertia: roundTo(fit.inertia, 2),
                silhouette_score: sil !== null ? sil : 0,
            });
        }
        return evalRows;
    }

    function selectOptimalK(evalRows, minBusinessK = 3, maxBusinessK = 6) {
        if (!evalRows.length) return 2;
        const inRange = evalRows.filter(r => r.k >= minBusinessK && r.k <= maxBusinessK);
        const candidates = inRange.length ? inRange : evalRows;
        const sorted = [...candidates].sort((a, b) =>
            b.silhouette_score !== a.silhouette_score
                ? b.silhouette_score - a.silhouette_score
                : a.k - b.k
        );
        return sorted[0].k;
    }

    function assignSegmentPersonas(XScaled, labels) {
        const clusterStats = new Map();
        for (let i = 0; i < labels.length; i++) {
            const cid = labels[i];
            if (!clusterStats.has(cid)) {
                clusterStats.set(cid, { cid, zR: 0, zF: 0, zM: 0, count: 0 });
            }
            const st = clusterStats.get(cid);
            st.zR += XScaled[i][0];
            st.zF += XScaled[i][1];
            st.zM += XScaled[i][2];
            st.count++;
        }

        const centroids = [...clusterStats.values()].map(st => ({
            cid: st.cid,
            zR: st.zR / st.count,
            zF: st.zF / st.count,
            zM: st.zM / st.count,
            valueScore: -(st.zR / st.count) + (st.zF / st.count) + (st.zM / st.count),
        }));

        centroids.sort((a, b) => b.valueScore - a.valueScore);
        const k = centroids.length;
        const mapping = new Map();

        if (k === 4) {
            mapping.set(centroids[0].cid, 'Champions');
            mapping.set(centroids[3].cid, 'At Risk / Hibernating');
            const midA = centroids[1];
            const midB = centroids[2];
            if (midA.zF + midA.zM >= midB.zF + midB.zM) {
                mapping.set(midA.cid, 'Loyal Customers');
                mapping.set(midB.cid, 'Potential Loyalists');
            } else {
                mapping.set(midB.cid, 'Loyal Customers');
                mapping.set(midA.cid, 'Potential Loyalists');
            }
            return mapping;
        }

        const tierNames = ['Champions', 'Loyal Customers', 'Potential Loyalists', 'Need Attention', 'At Risk / Hibernating'];
        centroids.forEach((c, rank) => {
            if (rank === k - 1 && k >= 2) {
                mapping.set(c.cid, 'At Risk / Hibernating');
            } else if (rank < tierNames.length - 1) {
                mapping.set(c.cid, tierNames[rank]);
            } else {
                mapping.set(c.cid, `Segment ${rank + 1}`);
            }
        });
        return mapping;
    }

    function ensureCustomerRfmScores(customers) {
        const rScores = assignQuintiles(customers.map(c => c.Recency_Raw), false);
        const fScores = assignQuintiles(customers.map(c => c.Frequency_Raw), true);
        const mScores = assignQuintiles(customers.map(c => c.Monetary_Raw), true);

        return customers.map((c, idx) => {
            const r = Number.isFinite(c.R_Score) ? c.R_Score : rScores[idx];
            const f = Number.isFinite(c.F_Score) ? c.F_Score : fScores[idx];
            const m = Number.isFinite(c.M_Score) ? c.M_Score : mScores[idx];
            const rfmScore = Number.isFinite(c.RFM_Score) ? c.RFM_Score : r + f + m;
            const avgOrderValue = Number.isFinite(c.AvgOrderValue)
                ? c.AvgOrderValue
                : (c.Frequency_Raw > 0 ? roundTo(c.Monetary_Raw / c.Frequency_Raw, 2) : 0);
            return {
                ...c,
                AvgOrderValue: avgOrderValue,
                R_Score: r,
                F_Score: f,
                M_Score: m,
                RFM_Score: rfmScore,
                RFM_Code: c.RFM_Code || `${r}${f}${m}`,
            };
        });
    }

    function buildSegmentProfiles(customers) {
        const totalCustomers = customers.length;
        const totalRevenue = customers.reduce((s, c) => s + c.Monetary_Raw, 0);
        const groups = new Map();

        for (const c of customers) {
            const key = `${c.Cluster}::${c.Segment}`;
            if (!groups.has(key)) {
                groups.set(key, { Cluster: c.Cluster, Segment: c.Segment, rows: [] });
            }
            groups.get(key).rows.push(c);
        }

        const profiles = [];
        for (const grp of groups.values()) {
            const rows = grp.rows;
            const count = rows.length;
            const segRev = rows.reduce((s, r) => s + r.Monetary_Raw, 0);
            const avgRec = rows.reduce((s, r) => s + r.Recency_Raw, 0) / count;
            const avgFreq = rows.reduce((s, r) => s + r.Frequency_Raw, 0) / count;
            const avgMon = segRev / count;
            const medMon = median(rows.map(r => r.Monetary_Raw));
            const avgAov = rows.reduce((s, r) => s + r.AvgOrderValue, 0) / count;
            const avgScore = rows.reduce((s, r) => s + r.RFM_Score, 0) / count;
            const pb = SEGMENT_PLAYBOOK[grp.Segment] || {};

            profiles.push({
                Cluster: grp.Cluster,
                Segment: grp.Segment,
                CustomerCount: count,
                TotalRevenue: roundTo(segRev, 2),
                AvgRecencyDays: roundTo(avgRec, 2),
                AvgFrequency: roundTo(avgFreq, 2),
                AvgMonetary: roundTo(avgMon, 2),
                MedianMonetary: roundTo(medMon, 2),
                AvgOrderValue: roundTo(avgAov, 2),
                AvgRFMScore: roundTo(avgScore, 2),
                CustomerSharePct: roundTo((count / totalCustomers) * 100, 2),
                RevenueSharePct: totalRevenue > 0 ? roundTo((segRev / totalRevenue) * 100, 2) : 0,
                PersonaDescription: pb.description || 'Behavioral customer cohort.',
                BusinessGoal: pb.goal || 'Optimize retention and basket size.',
                RecommendedAction: pb.recommendation || 'Tailor offers to purchase cadence.',
                PreferredChannel: pb.channel || 'Email',
            });
        }

        profiles.sort((a, b) => b.TotalRevenue - a.TotalRevenue);
        return profiles;
    }

    function escapeCsvCell(val) {
        const s = val === null || val === undefined ? '' : String(val);
        if (/[",\r\n]/.test(s)) {
            return `"${s.replace(/"/g, '""')}"`;
        }
        return s;
    }

    function buildRfmExportCsv(customers) {
        const cols = [
            'CustomerID', 'Country', 'PreferredCategory', 'PreferredChannel',
            'FirstPurchase', 'LastPurchase', 'TenureDays', 'RecencyDays',
            'OrderCount', 'LifetimeSpend', 'AvgOrderValue', 'TotalItems',
            'R_Score', 'F_Score', 'M_Score', 'RFM_Score', 'RFM_Code',
            'Cluster', 'Segment', 'IsRFMOutlier',
        ];
        const lines = [cols.join(',')];
        for (const c of customers) {
            const row = [
                c.CustomerID,
                c.Country || 'Unknown',
                c.PreferredCategory || 'General',
                c.PreferredChannel || 'Web',
                c.FirstPurchase || '',
                c.LastPurchase || '',
                c.TenureDays ?? '',
                c.Recency_Raw,
                c.Frequency_Raw,
                c.Monetary_Raw,
                c.AvgOrderValue,
                c.TotalItems ?? '',
                c.R_Score,
                c.F_Score,
                c.M_Score,
                c.RFM_Score,
                c.RFM_Code,
                c.Cluster,
                c.Segment,
                c.IsRFMOutlier ? 'True' : 'False',
            ];
            lines.push(row.map(escapeCsvCell).join(','));
        }
        return lines.join('\n');
    }

    function runRfmClusteringOnCustomers(customers, cleaningReport, sourceType, totalRevenueOverride, categoryRevenue) {
        if (customers.length < 3) {
            throw new Error(`Need at least 3 valid customers for K-Means clustering; got ${customers.length}.`);
        }

        const rCap = quantile(customers.map(c => c.Recency_Raw), 0.99);
        const fCap = quantile(customers.map(c => c.Frequency_Raw), 0.99);
        const mCap = quantile(customers.map(c => c.Monetary_Raw), 0.99);

        const treated = customers.map(c => ({
            ...c,
            Recency: Math.min(c.Recency_Raw, rCap),
            Frequency: Math.min(c.Frequency_Raw, fCap),
            Monetary: roundTo(Math.min(c.Monetary_Raw, mCap), 2),
            IsRFMOutlier: c.Monetary_Raw > mCap || c.Frequency_Raw > fCap,
        }));

        const logMatrix = treated.map(c => [
            Math.log1p(Math.max(0, c.Recency)),
            Math.log1p(Math.max(0, c.Frequency)),
            Math.log1p(Math.max(0, c.Monetary)),
        ]);
        const { scaled } = standardizeMatrix(logMatrix);
        const kEval = evaluateKRange(scaled, 2, 10);
        const optimalK = Math.max(2, Math.min(selectOptimalK(kEval), treated.length - 1));
        const fit = fitKMeans(scaled, optimalK, 10, 42);
        const silScore = computeSilhouetteScore(scaled, fit.labels);
        const personaMap = assignSegmentPersonas(scaled, fit.labels);

        const segmented = ensureCustomerRfmScores(treated).map((c, idx) => ({
            ...c,
            Cluster: fit.labels[idx],
            Segment: personaMap.get(fit.labels[idx]),
        }));

        const profiles = buildSegmentProfiles(segmented);
        return buildRfmDashboardResponse(
            segmented,
            profiles,
            optimalK,
            silScore,
            kEval,
            cleaningReport,
            sourceType,
            totalRevenueOverride,
            categoryRevenue
        );
    }

    function buildRfmDashboardResponse(
        segmented,
        profiles,
        optimalK,
        silScore,
        kEval,
        cleaningReport,
        sourceType,
        totalRevenueOverride,
        categoryRevenue
    ) {
        const totalRevenue = totalRevenueOverride !== null && totalRevenueOverride !== undefined
            ? totalRevenueOverride
            : roundTo(segmented.reduce((s, c) => s + c.Monetary_Raw, 0), 2);
        const avgFreq = roundTo(segmented.reduce((s, c) => s + c.Frequency_Raw, 0) / segmented.length, 2);
        const avgMonetary = roundTo(segmented.reduce((s, c) => s + c.Monetary_Raw, 0) / segmented.length, 2);

        const segments = {};
        const revLabels = [];
        const revValues = [];
        for (const p of profiles) {
            segments[p.Segment] = p.CustomerCount;
            revLabels.push(p.Segment);
            revValues.push(p.TotalRevenue);
        }

        return {
            mode: 'rfm',
            sourceType,
            cleaning: cleaningReport,
            stats: {
                totalCustomers: segmented.length,
                totalRevenue,
                avgFrequency: avgFreq,
                avgMonetary,
                silhouetteScore: silScore,
                optimalK,
            },
            segments,
            secondaryChart: {
                title: 'Revenue by Customer Segment ($)',
                labels: revLabels,
                values: revValues,
            },
            categoryRevenue: categoryRevenue || {},
            kEvaluation: kEval,
            profiles,
            exportCsv: buildRfmExportCsv(segmented),
        };
    }

    function analyzeTransactionsCsv(headers, records) {
        const initialRows = records.length;
        let missingCustomerIds = 0;
        let invalidDates = 0;
        let invalidNumerics = 0;
        let cancelledRows = 0;
        let invalidPrices = 0;
        let duplicateRows = 0;

        const seen = new Set();
        const cleaned = [];
        const hasCountry = headers.includes('Country');
        const hasCategory = headers.includes('Category');
        const hasChannel = headers.includes('Channel');
        const coreCols = new Set(['InvoiceNo', 'InvoiceDate', 'CustomerID', 'Country', 'Category', 'Channel', 'Quantity', 'UnitPrice']);
        const extraCols = headers.filter(h => !coreCols.has(h));

        for (const row of records) {
            if (isMissingId(row.CustomerID)) {
                missingCustomerIds++;
                continue;
            }
            const dateMs = parseDateMs(row.InvoiceDate);
            if (!Number.isFinite(dateMs)) {
                invalidDates++;
                continue;
            }
            const qty = parseNumber(row.Quantity);
            const unitPrice = parseNumber(row.UnitPrice);
            if (!Number.isFinite(qty) || !Number.isFinite(unitPrice)) {
                invalidNumerics++;
                continue;
            }
            const invoiceNo = String(row.InvoiceNo || '').trim();
            if (invoiceNo.toUpperCase().startsWith('C') || qty <= 0) {
                cancelledRows++;
                continue;
            }
            if (unitPrice <= 0) {
                invalidPrices++;
                continue;
            }

            const customerId = String(row.CustomerID).trim();
            const country = hasCountry ? normalizeText(row.Country, 'Unknown') : 'Unknown';
            const category = hasCategory ? normalizeText(row.Category, 'General') : 'General';
            const channel = hasChannel ? normalizeText(row.Channel, 'Web') : 'Web';

            const extraKey = extraCols.map(c => String(row[c] ?? '')).join('|');
            const dedupKey = `${invoiceNo}|${dateMs}|${customerId}|${country}|${category}|${channel}|${qty}|${unitPrice}|${extraKey}`;
            if (seen.has(dedupKey)) {
                duplicateRows++;
                continue;
            }
            seen.add(dedupKey);
            cleaned.push({
                InvoiceNo: invoiceNo,
                dateMs,
                CustomerID: customerId,
                Country: country,
                Category: category,
                Channel: channel,
                Quantity: qty,
                UnitPrice: unitPrice,
            });
        }

        if (!cleaned.length) {
            throw new Error('Cannot compute RFM on an empty transaction dataset after cleaning.');
        }

        const qtyCap = quantile(cleaned.map(r => r.Quantity), 0.99);
        const priceCap = quantile(cleaned.map(r => r.UnitPrice), 0.99);
        let qtyOutliers = 0;
        let priceOutliers = 0;
        let maxDateMs = -Infinity;
        let totalCleanedRevenue = 0;
        const catRevenueMap = new Map();

        for (const r of cleaned) {
            if (r.Quantity > qtyCap) {
                qtyOutliers++;
                r.Quantity = qtyCap;
            }
            if (r.UnitPrice > priceCap) {
                priceOutliers++;
                r.UnitPrice = roundTo(priceCap, 2);
            }
            r.TotalAmount = roundTo(r.Quantity * r.UnitPrice, 2);
            totalCleanedRevenue += r.TotalAmount;
            if (r.dateMs > maxDateMs) maxDateMs = r.dateMs;
            catRevenueMap.set(r.Category, (catRevenueMap.get(r.Category) || 0) + r.TotalAmount);
        }

        const MS_PER_DAY = 86400000;
        const snapshotMs = maxDateMs + MS_PER_DAY;
        const custAgg = new Map();

        for (const r of cleaned) {
            let agg = custAgg.get(r.CustomerID);
            if (!agg) {
                agg = {
                    CustomerID: r.CustomerID,
                    invoices: new Set(),
                    monetary: 0,
                    totalItems: 0,
                    minDateMs: r.dateMs,
                    maxDateMs: r.dateMs,
                    countries: [],
                    categories: [],
                    channels: [],
                };
                custAgg.set(r.CustomerID, agg);
            }
            agg.invoices.add(r.InvoiceNo);
            agg.monetary += r.TotalAmount;
            agg.totalItems += r.Quantity;
            if (r.dateMs < agg.minDateMs) agg.minDateMs = r.dateMs;
            if (r.dateMs > agg.maxDateMs) agg.maxDateMs = r.dateMs;
            agg.countries.push(r.Country);
            agg.categories.push(r.Category);
            agg.channels.push(r.Channel);
        }

        const customers = [...custAgg.values()].map(agg => {
            const frequency = agg.invoices.size;
            const monetary = roundTo(agg.monetary, 2);
            return {
                CustomerID: agg.CustomerID,
                Recency_Raw: Math.floor((snapshotMs - agg.maxDateMs) / MS_PER_DAY),
                Frequency_Raw: frequency,
                Monetary_Raw: monetary,
                TotalItems: roundTo(agg.totalItems, 2),
                FirstPurchase: formatIsoDate(agg.minDateMs),
                LastPurchase: formatIsoDate(agg.maxDateMs),
                TenureDays: Math.floor((agg.maxDateMs - agg.minDateMs) / MS_PER_DAY) + 1,
                Country: modeValue(agg.countries, 'Unknown'),
                PreferredCategory: modeValue(agg.categories, 'General'),
                PreferredChannel: modeValue(agg.channels, 'Web'),
                AvgOrderValue: roundTo(monetary / frequency, 2),
            };
        });

        const cleaningReport = {
            initial_rows: initialRows,
            final_rows: cleaned.length,
            rows_removed: initialRows - cleaned.length,
            retention_rate_pct: initialRows ? roundTo((cleaned.length / initialRows) * 100, 2) : 0,
            missing_customer_id_removed: missingCustomerIds,
            invalid_dates_removed: invalidDates,
            invalid_numerics_removed: invalidNumerics,
            cancelled_or_nonpositive_qty_removed: cancelledRows,
            nonpositive_unit_price_removed: invalidPrices,
            duplicate_rows_removed: duplicateRows,
            outliers_capped_quantity: qtyOutliers,
            outliers_capped_unit_price: priceOutliers,
        };

        const categoryRevenue = {};
        [...catRevenueMap.entries()]
            .sort((a, b) => b[1] - a[1])
            .forEach(([cat, val]) => { categoryRevenue[cat] = roundTo(val, 2); });

        return runRfmClusteringOnCustomers(
            customers,
            cleaningReport,
            'transactions',
            roundTo(totalCleanedRevenue, 2),
            categoryRevenue
        );
    }

    function analyzeCustomerRfmCsv(headers, records) {
        const headerSet = new Set(headers);
        const idCol = pickColumn(headerSet, ['CustomerID', 'customerID']);
        const recCol = pickColumn(headerSet, ['Recency', 'RecencyDays']);
        const freqCol = pickColumn(headerSet, ['Frequency', 'OrderCount']);
        const monCol = pickColumn(headerSet, ['Monetary', 'LifetimeSpend']);
        const hasSegmentCol = headerSet.has('Segment');

        const initialRows = records.length;
        let missingIds = 0;
        let invalidRows = 0;
        let duplicateRows = 0;
        const seenIds = new Set();
        const customers = [];

        for (const row of records) {
            if (isMissingId(row[idCol])) {
                missingIds++;
                continue;
            }
            const customerId = String(row[idCol]).trim();
            const rec = parseNumber(row[recCol]);
            const freq = parseNumber(row[freqCol]);
            const mon = parseNumber(row[monCol]);
            if (!Number.isFinite(rec) || !Number.isFinite(freq) || !Number.isFinite(mon) || rec < 0 || freq <= 0 || mon < 0) {
                invalidRows++;
                continue;
            }
            if (seenIds.has(customerId)) {
                duplicateRows++;
                continue;
            }
            seenIds.add(customerId);

            const rawRec = parseNumber(row.Recency_Raw ?? row.RecencyDays);
            const rawFreq = parseNumber(row.Frequency_Raw ?? row.OrderCount);
            const rawMon = parseNumber(row.Monetary_Raw ?? row.LifetimeSpend);

            customers.push({
                CustomerID: customerId,
                Recency: rec,
                Frequency: freq,
                Monetary: mon,
                Recency_Raw: Number.isFinite(rawRec) ? rawRec : rec,
                Frequency_Raw: Number.isFinite(rawFreq) && rawFreq > 0 ? rawFreq : freq,
                Monetary_Raw: Number.isFinite(rawMon) && rawMon >= 0 ? rawMon : mon,
                TotalItems: parseNumber(row.TotalItems),
                FirstPurchase: row.FirstPurchase ? String(row.FirstPurchase).trim() : '',
                LastPurchase: row.LastPurchase ? String(row.LastPurchase).trim() : '',
                TenureDays: parseNumber(row.TenureDays),
                Country: row.Country ? normalizeText(row.Country, 'Unknown') : 'Unknown',
                PreferredCategory: row.PreferredCategory ? normalizeText(row.PreferredCategory, 'General') : 'General',
                PreferredChannel: row.PreferredChannel ? normalizeText(row.PreferredChannel, 'Web') : 'Web',
                AvgOrderValue: parseNumber(row.AvgOrderValue),
                R_Score: parseNumber(row.R_Score),
                F_Score: parseNumber(row.F_Score),
                M_Score: parseNumber(row.M_Score),
                RFM_Score: parseNumber(row.RFM_Score),
                RFM_Code: row.RFM_Code ? String(row.RFM_Code).trim() : '',
                Cluster: parseNumber(row.Cluster),
                Segment: hasSegmentCol ? String(row.Segment || '').trim() : '',
                IsRFMOutlier: /^(true|1|yes)$/i.test(String(row.IsRFMOutlier || '').trim()),
            });
        }

        if (!customers.length) {
            throw new Error('No valid customer RFM rows remained after cleaning.');
        }

        const hasPrecomputedSegments = hasSegmentCol && customers.every(c => c.Segment !== '');
        const cleaningReport = {
            initial_rows: initialRows,
            final_rows: customers.length,
            rows_removed: initialRows - customers.length,
            retention_rate_pct: initialRows ? roundTo((customers.length / initialRows) * 100, 2) : 0,
            missing_customer_id_removed: missingIds,
            invalid_rfm_rows_removed: invalidRows,
            duplicate_rows_removed: duplicateRows,
            unique_customers: customers.length,
            has_precomputed_segments: hasPrecomputedSegments,
            outliers_flagged: customers.filter(c => c.IsRFMOutlier).length,
        };

        if (!hasPrecomputedSegments) {
            return runRfmClusteringOnCustomers(customers, cleaningReport, 'customer_rfm', null, {});
        }

        const uniqueSegs = [...new Set(customers.map(c => c.Segment))].sort();
        const segToId = new Map(uniqueSegs.map((s, idx) => [s, idx]));
        const scored = ensureCustomerRfmScores(customers).map(c => ({
            ...c,
            Cluster: Number.isFinite(c.Cluster) ? Math.round(c.Cluster) : segToId.get(c.Segment),
        }));

        const logMatrix = scored.map(c => [
            Math.log1p(Math.max(0, c.Recency)),
            Math.log1p(Math.max(0, c.Frequency)),
            Math.log1p(Math.max(0, c.Monetary)),
        ]);
        const { scaled } = standardizeMatrix(logMatrix);
        const kEval = scored.length >= 3 ? evaluateKRange(scaled, 2, 10) : [];
        const silScore = computeSilhouetteScore(scaled, scored.map(c => c.Cluster));
        const profiles = buildSegmentProfiles(scored);

        return buildRfmDashboardResponse(
            scored,
            profiles,
            uniqueSegs.length,
            silScore,
            kEval,
            cleaningReport,
            'customer_rfm_presegmented',
            null,
            {}
        );
    }

    function analyzeTelcoCsv(headers, records) {
        const initialRows = records.length;
        const seen = new Set();
        const deduped = [];
        for (const row of records) {
            const key = headers.map(h => String(row[h] ?? '')).join('|');
            if (seen.has(key)) continue;
            seen.add(key);
            deduped.push(row);
        }
        const duplicatesRemoved = initialRows - deduped.length;
        if (!deduped.length) {
            throw new Error('The CSV file has no valid Telco rows.');
        }

        const validTenures = [];
        const validCharges = [];
        const parsed = deduped.map(row => {
            const t = parseNumber(row.tenure);
            const m = parseNumber(row.MonthlyCharges);
            if (Number.isFinite(t)) validTenures.push(t);
            if (Number.isFinite(m)) validCharges.push(m);
            return {
                tenure: t,
                MonthlyCharges: m,
                Contract: headers.includes('Contract') ? normalizeText(row.Contract, 'Unknown') : null,
                Churn: headers.includes('Churn') ? String(row.Churn || '').trim() : '',
            };
        });

        const medTenure = validTenures.length ? median(validTenures) : 0;
        const medCharge = validCharges.length ? median(validCharges) : 0;
        for (const row of parsed) {
            row.tenure = Math.max(0, Number.isFinite(row.tenure) ? row.tenure : medTenure);
            row.MonthlyCharges = Math.max(0, Number.isFinite(row.MonthlyCharges) ? row.MonthlyCharges : medCharge);
        }

        const rawMatrix = parsed.map(r => [r.tenure, r.MonthlyCharges]);
        const { scaled, means, stds } = standardizeMatrix(rawMatrix);
        let kEval = [];
        let silScore = null;

        if (parsed.length <= 4) {
            parsed.forEach(r => {
                r.Segment = r.tenure > 40 ? 'Champions' : 'Potential Loyalists';
            });
        } else {
            kEval = evaluateKRange(scaled, 2, 8);
            const k = Math.min(4, parsed.length - 1);
            const fit = fitKMeans(scaled, k, 10, 42);
            silScore = computeSilhouetteScore(scaled, fit.labels);

            const origCentroids = fit.centroids.map(c => [
                c[0] * stds[0] + means[0],
                c[1] * stds[1] + means[1],
            ]);
            const medT = median(origCentroids.map(c => c[0]));
            const medC = median(origCentroids.map(c => c[1]));
            const used = new Set();
            const clusterMap = new Map();
            const fallbacks = ['Champions', 'Loyal Customers', 'Potential Loyalists', 'At Risk / Hibernating'];

            for (let cid = 0; cid < k; cid++) {
                const [tVal, cVal] = origCentroids[cid];
                let name;
                if (tVal >= medT && cVal >= medC) name = 'Champions';
                else if (tVal >= medT && cVal < medC) name = 'Loyal Customers';
                else if (tVal < medT && cVal >= medC) name = 'Potential Loyalists';
                else name = 'At Risk / Hibernating';

                if (used.has(name)) {
                    name = fallbacks.find(f => !used.has(f)) || `Segment ${cid + 1}`;
                }
                used.add(name);
                clusterMap.set(cid, name);
            }
            parsed.forEach((r, idx) => {
                r.Segment = clusterMap.get(fit.labels[idx]);
            });
        }

        const churnCount = parsed.filter(r => /^(yes|1|true)$/i.test(r.Churn)).length;
        const churnRate = headers.includes('Churn') ? roundTo((churnCount / parsed.length) * 100, 1) : 0;
        const avgTenure = roundTo(parsed.reduce((s, r) => s + r.tenure, 0) / parsed.length, 1);
        const avgCharge = roundTo(parsed.reduce((s, r) => s + r.MonthlyCharges, 0) / parsed.length, 2);

        const contractCounts = {};
        const segGroups = new Map();
        for (const r of parsed) {
            if (r.Contract) {
                contractCounts[r.Contract] = (contractCounts[r.Contract] || 0) + 1;
            }
            if (!segGroups.has(r.Segment)) segGroups.set(r.Segment, []);
            segGroups.get(r.Segment).push(r);
        }

        const segments = {};
        const profiles = [];
        for (const [segName, grp] of segGroups.entries()) {
            segments[segName] = grp.length;
            const grpChurn = headers.includes('Churn')
                ? roundTo((grp.filter(r => /^(yes|1|true)$/i.test(r.Churn)).length / grp.length) * 100, 1)
                : 0;
            const pb = SEGMENT_PLAYBOOK[segName] || {};
            profiles.push({
                Segment: segName,
                CustomerCount: grp.length,
                CustomerSharePct: roundTo((grp.length / parsed.length) * 100, 2),
                AvgTenure: roundTo(grp.reduce((s, r) => s + r.tenure, 0) / grp.length, 1),
                AvgMonthlyCharge: roundTo(grp.reduce((s, r) => s + r.MonthlyCharges, 0) / grp.length, 2),
                ChurnRatePct: grpChurn,
                RecommendedAction: pb.recommendation || 'Tailor retention outreach.',
            });
        }
        profiles.sort((a, b) => b.CustomerCount - a.CustomerCount);

        return {
            mode: 'telco',
            cleaning: {
                initial_rows: initialRows,
                final_rows: parsed.length,
                duplicates_removed: duplicatesRemoved,
            },
            stats: {
                totalCustomers: parsed.length,
                churnRate,
                avgTenure,
                avgCharge,
                silhouetteScore: silScore,
                optimalK: Math.min(4, Math.max(1, segGroups.size)),
            },
            segments,
            secondaryChart: {
                title: 'Contract Types',
                labels: Object.keys(contractCounts),
                values: Object.values(contractCounts),
            },
            kEvaluation: kEval,
            profiles,
        };
    }

    function analyzeCsvText(csvText) {
        const { headers, records } = parseCsvText(csvText);
        const schema = detectSchema(headers);
        if (schema === 'rfm_transactions') return analyzeTransactionsCsv(headers, records);
        if (schema === 'rfm_customers') return analyzeCustomerRfmCsv(headers, records);
        return analyzeTelcoCsv(headers, records);
    }

    const api = { analyzeCsvText, parseCsvText, detectSchema };
    if (typeof module !== 'undefined' && module.exports) {
        module.exports = api;
    } else {
        globalScope.SegmentsClientEngine = api;
    }
})(typeof window !== 'undefined' ? window : globalThis);
