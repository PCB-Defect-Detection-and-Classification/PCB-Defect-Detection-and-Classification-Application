document.addEventListener('DOMContentLoaded', () => {
    const templateInput = document.getElementById('template-input');
    const testInput = document.getElementById('test-input');
    const analyzeBtn = document.getElementById('analyze-btn');
    const loadingOverlay = document.getElementById('loading-overlay');

    const templatePreview = document.getElementById('template-preview');
    const testPreview = document.getElementById('test-preview');

    const annotatedImg = document.getElementById('annotated-img');
    const refTemplateImg = document.getElementById('ref-template-img');
    const refAlignedImg = document.getElementById('ref-aligned-img');
    const placeholderText = document.getElementById('placeholder-text');

    const resultsTable = document.getElementById('results-table');
    const resultsBody = document.getElementById('results-body');
    const noResultsText = document.getElementById('no-results-text');

    const exportBtn = document.getElementById('export-btn');
    let currentSessionId = null;

    // Handle Image Previews
    function handlePreview(input, previewElement) {
        const file = input.files[0];
        if (file) {
            const reader = new FileReader();
            reader.onload = (e) => {
                previewElement.src = e.target.result;
                previewElement.style.display = 'block';
                checkReady();
            };
            reader.readAsDataURL(file);
        }
    }

    templateInput.addEventListener('change', () => handlePreview(templateInput, templatePreview));
    testInput.addEventListener('change', () => handlePreview(testInput, testPreview));

    function checkReady() {
        analyzeBtn.disabled = !(templateInput.files.length > 0 && testInput.files.length > 0);
    }

    // Handle Analysis
    analyzeBtn.addEventListener('click', async () => {
        const formData = new FormData();
        formData.append('template', templateInput.files[0]);
        formData.append('test', testInput.files[0]);

        // UI Feedback
        loadingOverlay.style.display = 'flex';
        analyzeBtn.disabled = true;
        exportBtn.style.display = 'none'; // Hide export during new analysis
        placeholderText.style.display = 'none';

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (data.error) {
                alert('Inference Error: ' + data.error);
            } else {
                renderResults(data);
            }
        } catch (err) {
            console.error(err);
            alert('Technical Error: Failed to connect to backend inference engine.');
        } finally {
            loadingOverlay.style.display = 'none';
            analyzeBtn.disabled = false;
        }
    });

    // Handle Export
    exportBtn.addEventListener('click', () => {
        if (currentSessionId) {
            window.location.href = `/download/${currentSessionId}`;
        }
    });

    function renderResults(data) {
        // Store Session ID
        currentSessionId = data.session_id;

        // Render Images
        annotatedImg.src = 'data:image/jpeg;base64,' + data.annotated_image;
        annotatedImg.style.display = 'block';

        refTemplateImg.src = 'data:image/jpeg;base64,' + data.template_image;
        refAlignedImg.src = 'data:image/jpeg;base64,' + data.aligned_image;

        // Render Table
        resultsBody.innerHTML = '';
        if (data.results.length === 0) {
            noResultsText.textContent = 'Neural analysis complete: No defects detected in this circuit layer.';
            noResultsText.style.display = 'block';
            resultsTable.style.display = 'none';
            exportBtn.style.display = 'none';
        } else {
            noResultsText.style.display = 'none';
            resultsTable.style.display = 'table';
            exportBtn.style.display = 'block';

            data.results.forEach(res => {
                const row = document.createElement('tr');
                row.innerHTML = `
                    <td style="font-weight: 600; color: var(--accent-cyan)">${res.label.replace('_', ' ')}</td>
                    <td>
                        <div style="display: flex; align-items: center; gap: 0.5rem">
                            <span>${(res.confidence * 100).toFixed(1)}%</span>
                            <div class="confidence-bar">
                                <div class="confidence-fill" style="width: ${res.confidence * 100}%"></div>
                            </div>
                        </div>
                    </td>
                    <td style="font-family: monospace; font-size: 0.8rem; color: var(--text-secondary)">
                        [${res.bbox.join(', ')}]
                    </td>
                `;
                resultsBody.appendChild(row);
            });
        }
    }
});
