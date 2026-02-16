/**
 * Forge Upscaler — Frontend application (vanilla JS).
 *
 * Handles file upload, job configuration, real-time progress via
 * WebSocket, and job queue management. No frameworks — just clean,
 * efficient DOM manipulation.
 */

'use strict';

// ---------------------------------------------------------------------------
// Configuration & state
// ---------------------------------------------------------------------------

const API_BASE = '/api';
const WS_BASE = `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}`;

const state = {
    uploadedFilePath: null,
    uploadedFileName: null,
    uploadedFileSize: 0,
    currentJobId: null,
    ws: null,
    selectedModel: 'seedvr2',
    selectedScale: 2,
    selectedGpu: 'auto',
    gpuPanelOpen: false,
    jobRefreshInterval: null,
    gpuRefreshInterval: null,
    progressStartTime: null,
};

// ---------------------------------------------------------------------------
// Utility functions
// ---------------------------------------------------------------------------

function $(selector) {
    return document.querySelector(selector);
}

function $$(selector) {
    return document.querySelectorAll(selector);
}

function formatBytes(bytes) {
    if (bytes === 0) return '0 B';
    const units = ['B', 'KB', 'MB', 'GB', 'TB'];
    const i = Math.floor(Math.log(bytes) / Math.log(1024));
    return `${(bytes / Math.pow(1024, i)).toFixed(1)} ${units[i]}`;
}

function formatDuration(seconds) {
    if (!seconds || seconds <= 0) return '—';
    if (seconds < 60) return `${Math.round(seconds)}s`;
    if (seconds < 3600) {
        const m = Math.floor(seconds / 60);
        const s = Math.round(seconds % 60);
        return `${m}m ${s}s`;
    }
    const h = Math.floor(seconds / 3600);
    const m = Math.floor((seconds % 3600) / 60);
    return `${h}h ${m}m`;
}

function formatTimeAgo(isoString) {
    if (!isoString) return '';
    const date = new Date(isoString);
    const now = new Date();
    const diffMs = now - date;
    const diffS = Math.floor(diffMs / 1000);

    if (diffS < 60) return 'just now';
    if (diffS < 3600) return `${Math.floor(diffS / 60)}m ago`;
    if (diffS < 86400) return `${Math.floor(diffS / 3600)}h ago`;
    return date.toLocaleDateString();
}

function showToast(message, type = 'info') {
    const container = $('#toastContainer');
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    container.appendChild(toast);

    setTimeout(() => {
        toast.style.animation = 'slideOut 0.3s ease forwards';
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}

async function apiRequest(endpoint, options = {}) {
    try {
        const response = await fetch(`${API_BASE}${endpoint}`, {
            ...options,
            headers: {
                'Accept': 'application/json',
                ...options.headers,
            },
        });

        if (!response.ok) {
            const error = await response.json().catch(() => ({ detail: response.statusText }));
            throw new Error(error.detail || `HTTP ${response.status}`);
        }

        return await response.json();
    } catch (err) {
        console.error(`API error [${endpoint}]:`, err);
        throw err;
    }
}

// ---------------------------------------------------------------------------
// Upload handling
// ---------------------------------------------------------------------------

function initUploadZone() {
    const zone = $('#uploadZone');
    const input = $('#fileInput');

    // Click to browse
    zone.addEventListener('click', (e) => {
        if (e.target.closest('.upload-progress')) return;
        input.click();
    });

    input.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
        }
    });

    // Drag and drop
    zone.addEventListener('dragover', (e) => {
        e.preventDefault();
        zone.classList.add('dragover');
    });

    zone.addEventListener('dragleave', (e) => {
        e.preventDefault();
        zone.classList.remove('dragover');
    });

    zone.addEventListener('drop', (e) => {
        e.preventDefault();
        zone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleFileUpload(e.dataTransfer.files[0]);
        }
    });
}

async function handleFileUpload(file) {
    // Validate file type
    const validTypes = ['video/mp4', 'video/x-matroska', 'video/avi', 'video/quicktime',
                       'video/webm', 'video/x-flv', 'video/x-ms-wmv', 'video/x-m4v'];
    const validExtensions = ['.mp4', '.mkv', '.avi', '.mov', '.webm', '.flv', '.wmv', '.m4v'];
    const ext = '.' + file.name.split('.').pop().toLowerCase();

    if (!validTypes.includes(file.type) && !validExtensions.includes(ext)) {
        showToast('Unsupported file type. Please upload a video file.', 'error');
        return;
    }

    // Show progress
    const uploadContent = $('.upload-content');
    const uploadProgress = $('#uploadProgress');
    uploadContent.style.display = 'none';
    uploadProgress.style.display = 'block';

    const progressFill = $('#uploadProgressFill');
    const progressText = $('#uploadProgressText');

    try {
        const formData = new FormData();
        formData.append('file', file);

        const xhr = new XMLHttpRequest();

        const uploadPromise = new Promise((resolve, reject) => {
            xhr.upload.addEventListener('progress', (e) => {
                if (e.lengthComputable) {
                    const pct = (e.loaded / e.total) * 100;
                    progressFill.style.width = `${pct}%`;
                    progressText.textContent = `Uploading... ${formatBytes(e.loaded)} / ${formatBytes(e.total)} (${Math.round(pct)}%)`;
                }
            });

            xhr.addEventListener('load', () => {
                if (xhr.status >= 200 && xhr.status < 300) {
                    resolve(JSON.parse(xhr.responseText));
                } else {
                    try {
                        const err = JSON.parse(xhr.responseText);
                        reject(new Error(err.detail || `Upload failed (${xhr.status})`));
                    } catch {
                        reject(new Error(`Upload failed (${xhr.status})`));
                    }
                }
            });

            xhr.addEventListener('error', () => reject(new Error('Network error during upload')));
            xhr.addEventListener('abort', () => reject(new Error('Upload cancelled')));

            xhr.open('POST', `${API_BASE}/upload`);
            xhr.send(formData);
        });

        const result = await uploadPromise;

        // Success — store the path and show file info
        state.uploadedFilePath = result.path;
        state.uploadedFileName = result.filename;
        state.uploadedFileSize = result.size_bytes;

        // Hide upload zone content, show file info
        uploadContent.style.display = 'block';
        uploadProgress.style.display = 'none';

        $('#fileName').textContent = result.filename;
        $('#fileMeta').textContent = formatBytes(result.size_bytes);
        $('#fileInfo').style.display = 'flex';
        $('#uploadZone').style.display = 'none';

        // Show settings section
        $('#settingsSection').style.display = 'block';
        $('#settingsSection').scrollIntoView({ behavior: 'smooth', block: 'nearest' });

        showToast(`Uploaded ${result.filename} (${formatBytes(result.size_bytes)})`, 'success');

    } catch (err) {
        uploadContent.style.display = 'block';
        uploadProgress.style.display = 'none';
        showToast(`Upload failed: ${err.message}`, 'error');
    }
}

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

function selectModel(btn) {
    $$('.model-card').forEach(c => c.classList.remove('active'));
    btn.classList.add('active');
    state.selectedModel = btn.dataset.model;
}

function selectScale(btn) {
    $$('#scaleToggle .toggle-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    state.selectedScale = parseInt(btn.dataset.value);
}

function selectGpu(btn) {
    $$('#gpuToggle .toggle-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    state.selectedGpu = btn.dataset.value;
}

function getGpuIds() {
    if (state.selectedGpu === 'auto') return [0];
    return state.selectedGpu.split(',').map(Number);
}

// ---------------------------------------------------------------------------
// Start upscaling
// ---------------------------------------------------------------------------

async function startUpscale() {
    if (!state.uploadedFilePath) {
        showToast('Please upload a video first.', 'error');
        return;
    }

    const startBtn = $('#startBtn');
    startBtn.disabled = true;
    startBtn.innerHTML = '<span class="spinner"></span> Starting...';

    try {
        const body = {
            input_path: state.uploadedFilePath,
            model: state.selectedModel,
            scale: state.selectedScale,
            gpu_ids: getGpuIds(),
            denoise: $('#denoiseToggle').checked,
            output_format: $('#formatSelect').value,
            quality: $('#qualitySelect').value,
        };

        const result = await apiRequest('/upscale', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });

        state.currentJobId = result.job_id;
        state.progressStartTime = Date.now();

        // Transition to progress view
        $('#settingsSection').style.display = 'none';
        $('#uploadSection').style.display = 'none';
        $('#progressSection').style.display = 'block';
        $('#completionPanel').style.display = 'none';
        $('#errorPanel').style.display = 'none';

        // Reset progress UI
        $('#progressFill').style.width = '0%';
        $('#progressPercent').textContent = '0%';
        $('#stageBadge').textContent = 'Starting...';
        $('#stageBadge').className = 'progress-stage-badge';

        // Connect WebSocket for live progress
        connectProgressWs(result.job_id);

        showToast(`Job ${result.job_id} started — ${state.selectedModel} ${state.selectedScale}x`, 'success');
        refreshJobs();

    } catch (err) {
        showToast(`Failed to start upscale: ${err.message}`, 'error');
    } finally {
        startBtn.disabled = false;
        startBtn.innerHTML = '<span class="btn-icon">🔥</span> <span>Start Upscaling</span>';
    }
}

// ---------------------------------------------------------------------------
// WebSocket progress
// ---------------------------------------------------------------------------

function connectProgressWs(jobId) {
    if (state.ws) {
        state.ws.close();
    }

    const wsUrl = `${WS_BASE}/ws/progress/${jobId}`;
    console.log(`Connecting WebSocket: ${wsUrl}`);

    const ws = new WebSocket(wsUrl);
    state.ws = ws;

    ws.addEventListener('open', () => {
        console.log(`WebSocket connected for job ${jobId}`);
    });

    ws.addEventListener('message', (event) => {
        try {
            const data = JSON.parse(event.data);
            updateProgress(data);
        } catch (err) {
            console.error('Failed to parse WS message:', err);
        }
    });

    ws.addEventListener('close', () => {
        console.log(`WebSocket closed for job ${jobId}`);
        state.ws = null;
    });

    ws.addEventListener('error', (err) => {
        console.error('WebSocket error:', err);
    });
}

function updateProgress(data) {
    const pct = Math.min(data.percent || 0, 100);

    // Progress bar
    $('#progressFill').style.width = `${pct}%`;
    $('#progressPercent').textContent = `${pct.toFixed(1)}%`;

    // Position glow at the end of the progress bar
    const glow = $('#progressGlow');
    if (pct > 0 && pct < 100) {
        glow.style.opacity = '0.8';
        glow.style.left = `calc(${pct}% - 10px)`;
    } else {
        glow.style.opacity = '0';
    }

    // Stage badge
    const badge = $('#stageBadge');
    const stage = data.stage || data.status || 'processing';
    const stageLabels = {
        'waiting': 'Waiting...',
        'starting': 'Starting...',
        'processing': 'Processing...',
        'encoding': 'Encoding...',
        'complete': 'Complete ✓',
        'completed': 'Complete ✓',
        'failed': 'Failed ✗',
        'cancelled': 'Cancelled',
    };
    badge.textContent = stageLabels[stage] || stage;
    badge.className = 'progress-stage-badge';
    if (stage === 'complete' || stage === 'completed') badge.classList.add('complete');
    if (stage === 'failed') badge.classList.add('failed');

    // Stats
    if (data.total_frames > 0) {
        $('#statFrames').textContent = `${data.current_frame || 0} / ${data.total_frames}`;
    }
    if (data.fps > 0) {
        $('#statFps').textContent = `${data.fps.toFixed(1)}`;
    }
    if (data.eta_seconds > 0) {
        $('#statEta').textContent = formatDuration(data.eta_seconds);
    }
    if (data.gpu_utilization > 0) {
        $('#statGpu').textContent = `${data.gpu_utilization.toFixed(0)}%`;
    }
    if (data.output_resolution) {
        const inRes = data.input_resolution || '?';
        const outRes = data.output_resolution;
        $('#statResolution').textContent = `${inRes} → ${outRes}`;
    }

    // Elapsed time
    if (state.progressStartTime) {
        const elapsed = (Date.now() - state.progressStartTime) / 1000;
        $('#statElapsed').textContent = formatDuration(elapsed);
    }

    // Handle terminal states
    if (data.status === 'completed' || stage === 'complete') {
        handleJobComplete(data);
    } else if (data.status === 'failed' || stage === 'failed') {
        handleJobFailed(data);
    }
}

function handleJobComplete(data) {
    $('#completionPanel').style.display = 'flex';
    $('#errorPanel').style.display = 'none';

    const elapsed = data.duration_seconds || ((Date.now() - state.progressStartTime) / 1000);
    const outSize = data.output_size_bytes ? formatBytes(data.output_size_bytes) : '—';
    $('#completionDetails').textContent =
        `${data.input_resolution || '?'} → ${data.output_resolution || '?'} | ${formatDuration(elapsed)} | Output: ${outSize}`;

    $('#progressFill').style.width = '100%';
    $('#progressPercent').textContent = '100%';

    showToast('🎉 Upscale complete! Your video is ready.', 'success');
    refreshJobs();
}

function handleJobFailed(data) {
    $('#errorPanel').style.display = 'flex';
    $('#completionPanel').style.display = 'none';
    $('#errorMessage').textContent = data.error_message || 'Unknown error occurred.';
    showToast('❌ Upscale failed. Check the error details.', 'error');
    refreshJobs();
}

// ---------------------------------------------------------------------------
// Download
// ---------------------------------------------------------------------------

function downloadResult() {
    if (!state.currentJobId) return;
    window.open(`${API_BASE}/jobs/${state.currentJobId}/download`, '_blank');
}

// ---------------------------------------------------------------------------
// Job queue
// ---------------------------------------------------------------------------

async function refreshJobs() {
    try {
        const data = await apiRequest('/jobs');
        renderJobList(data.jobs || []);
    } catch (err) {
        console.error('Failed to refresh jobs:', err);
    }
}

function renderJobList(jobs) {
    const container = $('#jobList');

    if (jobs.length === 0) {
        container.innerHTML = '<div class="job-empty">No jobs yet — upload a video to get started.</div>';
        return;
    }

    container.innerHTML = jobs.map(job => {
        const progress = job.progress || {};
        const pct = progress.percent || 0;
        const modelLabel = {
            'seedvr2': '🥇 SeedVR2',
            'flashvsr': '🥈 FlashVSR',
            'realesrgan': '🥉 Real-ESRGAN',
        }[job.model] || job.model;

        const statusClass = job.status;
        const showProgress = job.status === 'processing';
        const showDownload = job.status === 'completed';

        return `
            <div class="job-item">
                <div class="job-status-dot ${statusClass}" title="${job.status}"></div>
                <div class="job-details">
                    <span class="job-name">${escapeHtml(job.input_filename)}</span>
                    <span class="job-meta">
                        <span>${modelLabel}</span>
                        <span>${job.scale}×</span>
                        <span>${job.input_resolution || '?'} → ${job.output_resolution || '?'}</span>
                        <span>${formatTimeAgo(job.created_at)}</span>
                        ${job.duration_seconds > 0 ? `<span>${formatDuration(job.duration_seconds)}</span>` : ''}
                    </span>
                </div>
                ${showProgress ? `
                    <div class="job-progress-mini">
                        <div class="job-progress-mini-bar">
                            <div class="job-progress-mini-fill" style="width: ${pct}%"></div>
                        </div>
                        <div class="job-progress-mini-text">${pct.toFixed(1)}%</div>
                    </div>
                ` : '<div></div>'}
                <div class="job-actions">
                    ${showDownload ? `
                        <button class="btn btn-secondary btn-sm" onclick="window.open('${API_BASE}/jobs/${job.job_id}/download', '_blank')">
                            ↓ Download
                        </button>
                    ` : ''}
                    <button class="btn btn-ghost btn-sm" onclick="app.deleteJob('${job.job_id}')" title="Delete">
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 01-2 2H7a2 2 0 01-2-2V6m3 0V4a2 2 0 012-2h4a2 2 0 012 2v2"/></svg>
                    </button>
                </div>
            </div>
        `;
    }).join('');
}

function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}

async function deleteJob(jobId) {
    if (!confirm('Delete this job and its files?')) return;

    try {
        await apiRequest(`/jobs/${jobId}`, { method: 'DELETE' });
        showToast(`Job ${jobId} deleted.`, 'info');
        refreshJobs();
    } catch (err) {
        showToast(`Failed to delete job: ${err.message}`, 'error');
    }
}

// ---------------------------------------------------------------------------
// GPU panel
// ---------------------------------------------------------------------------

function toggleGpuPanel() {
    const panel = $('#gpuPanel');
    state.gpuPanelOpen = !state.gpuPanelOpen;

    if (state.gpuPanelOpen) {
        panel.style.display = 'block';
        refreshGpuStatus();
        state.gpuRefreshInterval = setInterval(refreshGpuStatus, 3000);
    } else {
        panel.style.display = 'none';
        if (state.gpuRefreshInterval) {
            clearInterval(state.gpuRefreshInterval);
            state.gpuRefreshInterval = null;
        }
    }
}

async function refreshGpuStatus() {
    try {
        const data = await apiRequest('/gpu-status');
        renderGpuCards(data.gpus || []);

        // Update header badge
        const badge = $('#gpuBadge');
        const dot = badge.querySelector('.gpu-dot');
        if (data.gpus.length > 0) {
            dot.classList.remove('offline');
            badge.querySelector('.gpu-label').textContent = `${data.gpus.length} GPU${data.gpus.length > 1 ? 's' : ''}`;
        } else {
            dot.classList.add('offline');
            badge.querySelector('.gpu-label').textContent = 'No GPU';
        }
    } catch (err) {
        console.error('Failed to fetch GPU status:', err);
    }
}

function renderGpuCards(gpus) {
    const container = $('#gpuCards');

    if (gpus.length === 0) {
        container.innerHTML = '<div class="gpu-card-placeholder">No GPUs detected (nvidia-smi not available)</div>';
        return;
    }

    container.innerHTML = gpus.map(gpu => {
        const memPct = (gpu.memory_used_mb / gpu.memory_total_mb * 100);
        const utilClass = gpu.utilization < 30 ? 'low' : gpu.utilization < 70 ? 'medium' : 'high';
        const memClass = memPct < 30 ? 'low' : memPct < 70 ? 'medium' : 'high';
        const tempClass = gpu.temperature > 80 ? 'hot' : '';

        return `
            <div class="gpu-card">
                <div class="gpu-card-header">
                    <span class="gpu-card-name">GPU ${gpu.index}: ${escapeHtml(gpu.name)}</span>
                    <span class="gpu-card-temp ${tempClass}">${gpu.temperature}°C</span>
                </div>
                <div class="gpu-bar-container">
                    <div class="gpu-bar-label">
                        <span>Utilization</span>
                        <span>${gpu.utilization.toFixed(0)}%</span>
                    </div>
                    <div class="gpu-bar">
                        <div class="gpu-bar-fill ${utilClass}" style="width: ${gpu.utilization}%"></div>
                    </div>
                </div>
                <div class="gpu-bar-container">
                    <div class="gpu-bar-label">
                        <span>Memory</span>
                        <span>${(gpu.memory_used_mb / 1024).toFixed(1)} / ${(gpu.memory_total_mb / 1024).toFixed(1)} GB</span>
                    </div>
                    <div class="gpu-bar">
                        <div class="gpu-bar-fill ${memClass}" style="width: ${memPct.toFixed(1)}%"></div>
                    </div>
                </div>
            </div>
        `;
    }).join('');
}

// ---------------------------------------------------------------------------
// UI state management
// ---------------------------------------------------------------------------

function clearUpload() {
    state.uploadedFilePath = null;
    state.uploadedFileName = null;
    state.uploadedFileSize = 0;

    $('#fileInfo').style.display = 'none';
    $('#uploadZone').style.display = 'block';
    $('#settingsSection').style.display = 'none';
    $('#fileInput').value = '';
}

function resetToUpload() {
    // Close WebSocket
    if (state.ws) {
        state.ws.close();
        state.ws = null;
    }

    state.currentJobId = null;
    state.progressStartTime = null;

    // Reset UI
    clearUpload();
    $('#progressSection').style.display = 'none';
    $('#uploadSection').style.display = 'block';

    // Scroll to top
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------

async function init() {
    console.log('⚒️ Forge Upscaler UI initializing...');

    // Set up upload zone
    initUploadZone();

    // Fetch initial data
    try {
        const health = await apiRequest('/health');
        if (health.version) {
            $('#appVersion').textContent = health.version;
        }
    } catch (err) {
        console.warn('Health check failed:', err);
    }

    // Load existing jobs
    refreshJobs();

    // Refresh jobs periodically
    state.jobRefreshInterval = setInterval(refreshJobs, 10000);

    // Initial GPU status
    refreshGpuStatus();

    console.log('⚒️ Forge Upscaler UI ready.');
}

// ---------------------------------------------------------------------------
// Public API (exposed to onclick handlers)
// ---------------------------------------------------------------------------

const app = {
    selectModel,
    selectScale,
    selectGpu,
    startUpscale,
    downloadResult,
    deleteJob,
    clearUpload,
    resetToUpload,
    refreshJobs,
    toggleGpuPanel,
};

// Make app globally accessible
window.app = app;

// Boot
document.addEventListener('DOMContentLoaded', init);
