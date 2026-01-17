// Vetted.ai Frontend JavaScript

let currentAssessmentId = null;
let pollInterval = null;
let assessmentResult = null;
const phaseOrder = ['ingestion', 'architect', 'detective', 'analyst', 'reporter', 'biographer', 'encoder', 'complete'];

// Initialize on page load
document.addEventListener('DOMContentLoaded', function () {
    console.log('Vetted.ai Frontend Loaded');

    // Setup form submission
    const form = document.getElementById('assessmentForm');
    form.addEventListener('submit', handleFormSubmit);

    // Setup tab switching
    const tabBtns = document.querySelectorAll('.tab-btn');
    tabBtns.forEach(btn => {
        btn.addEventListener('click', function () {
            switchTab(this.dataset.tab);
        });
    });
});

// Handle form submission
async function handleFormSubmit(e) {
    e.preventDefault();

    const reposText = document.getElementById('repo_urls').value.trim();
    const candidateName = document.getElementById('candidate_name').value.trim();
    
    // ✅ NEW: Get and parse email list
    const emailsText = document.getElementById('candidate_emails').value.trim();
    // Split by comma, trim whitespace, and remove empty entries
    const candidateEmails = emailsText 
        ? emailsText.split(',').map(email => email.trim()).filter(email => email.length > 0)
        : [];

    const urls = reposText.split('\n').filter(url => url.trim());

    if (urls.length < 1 || urls.length > 5) {
        alert('Please enter 1-5 repository URLs');
        return;
    }

    // Disable button and show loading
    const btn = document.getElementById('startBtn');
    const btnText = document.getElementById('btnText');
    const btnSpinner = document.getElementById('btnSpinner');

    btn.disabled = true;
    btnText.textContent = 'Starting...';
    btnSpinner.classList.remove('hidden');

    try {
        const response = await fetch('/api/assessments', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                repo_urls: urls,
                candidate_name: candidateName || null,
                candidate_emails: candidateEmails // ✅ Pass the array to backend
            })
        });

        const data = await response.json();
        currentAssessmentId = data.assessment_id;

        // Show progress section and stop button
        document.getElementById('progressSection').classList.remove('hidden');
        document.getElementById('stopBtn').classList.remove('hidden');
        document.getElementById('startBtn').classList.add('hidden');

        // Poll immediately first, then start interval
        await pollStatus();

        // Start polling - 300ms for real-time feel
        pollInterval = setInterval(pollStatus, 300);

    } catch (error) {
        console.error('Error starting assessment:', error);
        alert('Error starting assessment: ' + error.message);

        // Reset button
        btn.disabled = false;
        btnText.textContent = 'Start Assessment';
        btnSpinner.classList.add('hidden');
    }
}

// Stop assessment
async function stopAssessment() {
    if (!currentAssessmentId) return;

    const stopBtn = document.getElementById('stopBtn');
    const activeAgent = document.getElementById('metricAgents').textContent;
    const agentName = activeAgent ? activeAgent.replace(' ⚡', '') : 'Unknown';
    const isAgentRunning = activeAgent && activeAgent.includes('⚡');

    // Immediately show stopping state
    stopBtn.disabled = true;
    stopBtn.innerHTML = '<i class="fas fa-spinner fa-spin mr-2"></i> Stopping...';
    stopBtn.classList.remove('bg-red-600', 'hover:bg-red-700');
    stopBtn.classList.add('bg-yellow-600', 'cursor-not-allowed');

    // Show notification banner
    showStopNotification(agentName, isAgentRunning);

    // Add stopping message to log
    const logConsole = document.getElementById('logConsole');
    const stoppingMsg = document.createElement('div');
    stoppingMsg.className = 'log-entry log-warning';
    stoppingMsg.id = 'stoppingMessage';

    const timeEstimate = isAgentRunning
        ? '30 sec - 2 min (waiting for agent to finish)'
        : '~10 seconds';

    stoppingMsg.innerHTML = `<span class="log-timestamp">[${new Date().toLocaleTimeString()}]</span> <span><i class="fas fa-hourglass-half fa-spin mr-1"></i> ⏳ STOPPING... ETA: ${timeEstimate}</span>`;
    logConsole.appendChild(stoppingMsg);
    logConsole.scrollTop = logConsole.scrollHeight;

    try {
        const response = await fetch(`/api/assessments/${currentAssessmentId}/stop`, {
            method: 'POST'
        });

        if (response.ok) {
            const data = await response.json();
            const stoppingMsgEl = document.getElementById('stoppingMessage');
            if (stoppingMsgEl && data.note) {
                stoppingMsgEl.innerHTML = `<span class="log-timestamp">[${new Date().toLocaleTimeString()}]</span> <span><i class="fas fa-hourglass-half fa-spin mr-1"></i> ⏳ ${data.note}</span>`;
            }

            setTimeout(() => {
                clearInterval(pollInterval);
                if (stoppingMsgEl) {
                    stoppingMsgEl.innerHTML = `<span class="log-timestamp">[${new Date().toLocaleTimeString()}]</span> <span><i class="fas fa-stop-circle mr-1"></i> ⛔ Assessment stopped successfully</span>`;
                }
                removeStopNotification();
                resetUI();
            }, 1500);
        } else {
            const error = await response.json();
            throw new Error(error.detail || 'Failed to stop');
        }
    } catch (error) {
        console.error('Error stopping assessment:', error);
        stopBtn.disabled = false;
        stopBtn.innerHTML = '<i class="fas fa-stop mr-2"></i> Stop Assessment';
        stopBtn.classList.remove('bg-yellow-600', 'cursor-not-allowed');
        stopBtn.classList.add('bg-red-600', 'hover:bg-red-700');
        alert('Error stopping assessment: ' + error.message);
    }
}

// Poll assessment status
async function pollStatus() {
    if (!currentAssessmentId) return;

    try {
        const response = await fetch(`/api/assessments/${currentAssessmentId}`);
        const data = await response.json();

        // Update progress bar
        const progress = Math.round(data.progress);
        document.getElementById('progressBar').style.width = progress + '%';
        document.getElementById('progressPercent').textContent = progress + '%';

        // Update metrics
        document.getElementById('metricTime').textContent = data.elapsed_seconds + 's';
        
        const projectDisplay = data.current_project > data.projects_completed
            ? `${data.current_project}/${data.total_projects}`
            : `${data.projects_completed}/${data.total_projects}`;
        document.getElementById('metricProjects').textContent = projectDisplay;

        document.getElementById('metricAPI').textContent = data.api_calls;

        const agentDisplay = data.active_agent
            ? `${data.active_agent} ⚡`
            : Object.keys(data.agent_timings).length;
        document.getElementById('metricAgents').textContent = agentDisplay;

        // Update timeline & logs
        updatePhaseTimeline(data.current_phase, data.active_agent);
        updateLogs(data.logs);

        // Check completion state
        if (data.status === 'complete') {
            clearInterval(pollInterval);
            await loadResults();
        } else if (data.status === 'error') {
            clearInterval(pollInterval);
            alert('Assessment failed: ' + data.errors.join(', '));
            resetUI();
        } else if (data.status === 'stopped') {
            clearInterval(pollInterval);
            resetUI();
        }

    } catch (error) {
        console.error('Poll error:', error);
    }
}

// Update phase timeline
function updatePhaseTimeline(currentPhase, activeAgent) {
    const badges = document.querySelectorAll('.phase-badge');
    const currentIndex = phaseOrder.indexOf(currentPhase);

    badges.forEach((badge, index) => {
        const phase = badge.dataset.phase;
        const phaseIndex = phaseOrder.indexOf(phase);
        badge.removeAttribute('data-status');

        if (phaseIndex < currentIndex) {
            badge.setAttribute('data-status', 'complete');
        } else if (phaseIndex === currentIndex) {
            badge.setAttribute('data-status', 'active');
        } else {
            badge.setAttribute('data-status', 'pending');
        }
    });
}

// Update logs
function updateLogs(logs) {
    const logConsole = document.getElementById('logConsole');
    if (!logConsole) return;

    if (logs.length === 0) {
        logConsole.innerHTML = '<div class="log-entry text-gray-400"><i class="fas fa-info-circle mr-2"></i>No logs yet...</div>';
        return;
    }

    logConsole.innerHTML = logs.map(log => {
        const levelClass = 'log-' + log.level;
        const agent = log.agent ? `<span class="font-semibold">[${log.agent}]</span> ` : '';
        const icon = getLogIcon(log.level);

        return `
            <div class="log-entry">
                <span class="log-timestamp">[${log.timestamp}]</span>
                <span class="${levelClass}">
                    ${icon} ${agent}${escapeHtml(log.message)}
                </span>
            </div>
        `;
    }).join('');

    logConsole.scrollTop = logConsole.scrollHeight;
}

// Get icon for log level
function getLogIcon(level) {
    const icons = {
        'success': '<i class="fas fa-check-circle mr-1"></i>',
        'error': '<i class="fas fa-exclamation-circle mr-1"></i>',
        'warning': '<i class="fas fa-exclamation-triangle mr-1"></i>',
        'info': '<i class="fas fa-info-circle mr-1"></i>',
        'processing': '<i class="fas fa-spinner fa-spin mr-1"></i>'
    };
    return icons[level] || '';
}

// Load results
async function loadResults() {
    try {
        const response = await fetch(`/api/assessments/${currentAssessmentId}/result`);
        assessmentResult = await response.json();

        document.getElementById('resultsSection').classList.remove('hidden');
        document.getElementById('resultsSection').scrollIntoView({ behavior: 'smooth' });

        document.getElementById('biographyText').textContent = assessmentResult.biography;

        // Populate Reports (Agent 4)
        const reportsContainer = document.getElementById('reportsContainer');
        reportsContainer.innerHTML = assessmentResult.projects.map((p, i) => `
            <div class="bg-gradient-to-br from-white to-indigo-50 rounded-xl p-6 border-2 border-indigo-200 shadow-lg">
                <div class="flex items-center justify-between mb-4">
                    <h4 class="text-xl font-bold text-indigo-900">
                        <i class="fas fa-folder-open mr-2"></i>
                        Project ${i + 1}: ${escapeHtml(p.url.split('/').pop())}
                    </h4>
                    <span class="bg-indigo-600 text-white px-3 py-1 rounded-full text-sm font-semibold">
                        <i class="fas fa-robot mr-1"></i>Agent 4 Report
                    </span>
                </div>
                <p class="text-sm text-indigo-600 mb-4"><i class="fas fa-link mr-2"></i>${escapeHtml(p.url)}</p>
                <div class="bg-white rounded-lg p-6 shadow-inner border border-indigo-100">
                    <div class="prose prose-indigo max-w-none">
                        <pre class="whitespace-pre-wrap text-gray-800 leading-relaxed font-sans">${escapeHtml(p.report)}</pre>
                    </div>
                </div>
            </div>
        `).join('');

        // Populate Tech Stack & Strengths
        const techStack = document.getElementById('techStack');
        const techs = assessmentResult.encoded_data.tech_stack || [];
        techStack.innerHTML = techs.map(t => `<span class="tech-chip">${escapeHtml(t)}</span>`).join('');

        const frameworks = document.getElementById('frameworks');
        const fws = assessmentResult.encoded_data.frameworks || [];
        frameworks.innerHTML = fws.map(f => `<span class="tech-chip">${escapeHtml(f)}</span>`).join('');

        const strengths = document.getElementById('strengths');
        const strs = assessmentResult.encoded_data.primary_strengths || [];
        strengths.innerHTML = strs.map(s => `<li>${escapeHtml(s)}</li>`).join('');

        const growthAreas = document.getElementById('growthAreas');
        const gas = assessmentResult.encoded_data.growth_areas || [];
        growthAreas.innerHTML = gas.map(g => `<li>${escapeHtml(g)}</li>`).join('');

        // Populate Projects
        const projectsContainer = document.getElementById('projectsContainer');
        projectsContainer.innerHTML = assessmentResult.projects.map((p, i) => `
            <div class="project-card">
                <h4><i class="fas fa-folder-open mr-2 text-indigo-600"></i>Project ${i + 1}: ${escapeHtml(p.url.split('/').pop())}</h4>
                <p class="text-sm text-gray-600 mb-3"><i class="fas fa-link mr-2"></i>${escapeHtml(p.url)}</p>
                
                <details class="mb-3"><summary><i class="fas fa-drafting-compass mr-2"></i>Blueprint</summary><pre class="mt-2">${escapeHtml(p.blueprint)}</pre></details>
                <details class="mb-3"><summary><i class="fas fa-question-circle mr-2"></i>Questions</summary><ul class="mt-2 list-disc list-inside bg-white p-4 rounded-lg">${p.questions.map(q => `<li>${escapeHtml(q)}</li>`).join('')}</ul></details>
                <details class="mb-3"><summary><i class="fas fa-search mr-2"></i>Evidence</summary><pre class="mt-2">${escapeHtml(p.evidence)}</pre></details>
                <details open class="mb-3"><summary class="bg-gradient-to-r from-indigo-50 to-purple-50 p-3 rounded-lg font-bold text-indigo-700"><i class="fas fa-file-alt mr-2"></i>Assessment Report</summary><div class="mt-2 bg-white p-6 rounded-lg border-l-4 border-indigo-500 shadow-sm"><pre class="whitespace-pre-wrap text-gray-800 leading-relaxed">${escapeHtml(p.report)}</pre></div></details>
            </div>
        `).join('');

        // Reset UI
        const btn = document.getElementById('startBtn');
        const btnText = document.getElementById('btnText');
        const btnSpinner = document.getElementById('btnSpinner');
        const stopBtn = document.getElementById('stopBtn');

        btn.disabled = false;
        btnText.textContent = 'Start New Assessment';
        btnSpinner.classList.add('hidden');
        btn.classList.remove('hidden');
        stopBtn.classList.add('hidden');

    } catch (error) {
        console.error('Load results error:', error);
        alert('Error loading results: ' + error.message);
    }
}

function switchTab(tabName) {
    document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
    document.querySelector(`[data-tab="${tabName}"]`).classList.add('active');
    document.querySelectorAll('.tab-content').forEach(content => {
        content.classList.remove('active');
        content.classList.add('hidden');
    });
    const targetTab = document.getElementById('tab' + tabName.charAt(0).toUpperCase() + tabName.slice(1));
    targetTab.classList.remove('hidden');
    targetTab.classList.add('active');
}

function downloadJSON() {
    if (!assessmentResult) return;
    const blob = new Blob([JSON.stringify(assessmentResult, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `assessment_${currentAssessmentId}.json`;
    a.click();
    URL.revokeObjectURL(url);
}

function downloadMarkdown() {
    if (!assessmentResult) return;
    const md = `# Assessment Report\n\n## Professional Profile\n${assessmentResult.biography}\n\n## Projects\n${assessmentResult.projects.map((p, i) => `### Project ${i + 1}: ${p.url}\n${p.report}`).join('\n')}`;
    const blob = new Blob([md], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `assessment_${currentAssessmentId}.md`;
    a.click();
    URL.revokeObjectURL(url);
}

async function downloadLogs() {
    if (!currentAssessmentId) return;
    try {
        const response = await fetch(`/api/assessments/${currentAssessmentId}/logs`);
        const data = await response.json();
        const logText = data.logs.map(l => `[${l.timestamp}] [${l.level.toUpperCase()}] ${l.agent ? '[' + l.agent + '] ' : ''}${l.message}`).join('\n');
        const blob = new Blob([logText], { type: 'text/plain' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `assessment_logs_${currentAssessmentId}.txt`;
        a.click();
        URL.revokeObjectURL(url);
    } catch (error) {
        console.error('Download logs error:', error);
    }
}

function resetUI() {
    const btn = document.getElementById('startBtn');
    const btnText = document.getElementById('btnText');
    const btnSpinner = document.getElementById('btnSpinner');
    const stopBtn = document.getElementById('stopBtn');
    btn.disabled = false;
    btnText.textContent = 'Start Assessment';
    btnSpinner.classList.add('hidden');
    btn.classList.remove('hidden');
    stopBtn.classList.add('hidden');
}

function showStopNotification(agentName, isAgentRunning) {
    removeStopNotification();
    const notification = document.createElement('div');
    notification.id = 'stopNotificationBanner';
    notification.style.cssText = `position: fixed; top: 20px; left: 50%; transform: translateX(-50%); background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); color: white; padding: 16px 24px; border-radius: 12px; box-shadow: 0 10px 40px rgba(0,0,0,0.3); z-index: 9999; display: flex; align-items: center; gap: 12px; font-weight: 500; animation: slideDown 0.3s ease-out;`;
    const timeEstimate = isAgentRunning ? '30 sec - 2 min' : '~10 sec';
    notification.innerHTML = `<i class="fas fa-spinner fa-spin" style="font-size: 20px;"></i><div><div style="font-size: 14px; font-weight: 600;">⏳ Stopping Assessment...</div><div style="font-size: 12px; opacity: 0.9;">${isAgentRunning ? `Waiting for "${agentName}" to finish` : 'Stopping shortly'} • ETA: ${timeEstimate}</div></div>`;
    
    const style = document.createElement('style');
    style.id = 'stopNotificationStyle';
    style.textContent = `@keyframes slideDown { from { opacity: 0; transform: translateX(-50%) translateY(-20px); } to { opacity: 1; transform: translateX(-50%) translateY(0); } }`;
    document.head.appendChild(style);
    document.body.appendChild(notification);
}

function removeStopNotification() {
    const notification = document.getElementById('stopNotificationBanner');
    if (notification) notification.remove();
    const style = document.getElementById('stopNotificationStyle');
    if (style) style.remove();
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}