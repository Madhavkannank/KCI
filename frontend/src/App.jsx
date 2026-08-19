import React, { useState, useEffect } from 'react';
import { Upload, Download, Activity, ShieldAlert, Cpu, Eye, FileText, CheckCircle2, AlertTriangle } from 'lucide-react';

export default function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [inspectionResult, setInspectionResult] = useState(null);
  const [viewMode, setViewMode] = useState('overlay'); // 'original', 'overlay'
  const [healthStatus, setHealthStatus] = useState(null);

  // Check Backend Health on Mount
  useEffect(() => {
    fetch('/api/health')
      .then(res => res.json())
      .then(data => setHealthStatus(data))
      .catch(err => console.log('Backend health check warning:', err));
  }, []);

  // Handle File Upload from User
  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setImagePreview(URL.createObjectURL(file));
      setInspectionResult(null);
    }
  };

  // Run Inference Request
  const runInspection = async () => {
    if (!selectedFile) return;
    setLoading(true);

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const res = await fetch('/api/inspect/upload', {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) throw new Error('Inspection request failed.');
      const data = await res.json();
      setInspectionResult(data);
      setViewMode('overlay');
    } catch (err) {
      alert('Error connecting to inspection service: ' + err.message);
    } finally {
      setLoading(false);
    }
  };

  // Download PDF Report
  const downloadReport = async () => {
    if (!inspectionResult) return;
    try {
      const res = await fetch('/api/inspect/report', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(inspectionResult),
      });
      const blob = await res.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `inspection_report_${Date.now()}.pdf`;
      a.click();
    } catch (err) {
      alert('Failed to generate PDF report: ' + err.message);
    }
  };

  return (
    <div className="app-container">
      {/* App Header */}
      <header className="app-header">
        <div className="header-brand">
          <div className="brand-icon">T8</div>
          <div className="brand-text">
            <h1>Infrastructure Defect Detection & Risk Assessment</h1>
            <p>Smart India Hackathon 2026 | Problem T8-P4 | dacl10k Benchmark</p>
          </div>
        </div>

        <div className="header-status">
          <div className="status-pill">
            <Cpu size={14} className="text-cyan" />
            <span>GPU: {healthStatus?.gpu_name || 'NVIDIA RTX 3050 6GB'}</span>
          </div>
          <div className="status-pill">
            <Activity size={14} />
            <span>FPN-EfficientNet-B4 (640x640)</span>
          </div>
          <div className="status-pill">
            <div className={`status-dot ${healthStatus?.status === 'online' ? 'active' : ''}`} />
            <span>{healthStatus?.status === 'online' ? 'API Ready (42.15% mIoU)' : 'Connecting...'}</span>
          </div>
        </div>
      </header>

      {/* Main Grid Content */}
      <div className="main-content">
        {/* Left Control Panel */}
        <aside className="panel left">
          <div className="panel-title">
            <Upload size={16} />
            <span>Upload Inspection Image</span>
          </div>

          {/* Upload Dropzone */}
          <div className="upload-box" onClick={() => document.getElementById('file-input').click()}>
            <input 
              id="file-input"
              type="file" 
              accept="image/*" 
              onChange={handleFileChange}
              style={{ display: 'none' }}
            />
            <Upload size={32} className="upload-icon" />
            <p className="upload-text">
              {selectedFile ? selectedFile.name : 'Select or drag & drop bridge image (JPG/PNG)'}
            </p>
            <span style={{ fontSize: '11px', color: 'var(--text-dim)' }}>
              Evaluated at 640x640 multi-scale resolution
            </span>
          </div>

          {/* Action Button */}
          <button 
            className="btn-primary" 
            onClick={runInspection} 
            disabled={!selectedFile || loading}
          >
            {loading ? (
              <div className="spinner" />
            ) : (
              <>
                <Activity size={16} />
                <span>Run Full Inspection</span>
              </>
            )}
          </button>

          {/* Target Class Legend */}
          <div className="legend-box">
            <p className="legend-title">Target Defect Legend</p>
            <div className="legend-items">
              <div className="legend-item">
                <div className="legend-color color-crack" />
                <span>Crack (W=0.20)</span>
              </div>
              <div className="legend-item">
                <div className="legend-color color-rust" />
                <span>Rust (W=0.15)</span>
              </div>
              <div className="legend-item">
                <div className="legend-color color-spalling" />
                <span>Spalling (W=0.30)</span>
              </div>
              <div className="legend-item">
                <div className="legend-color color-rebars" />
                <span>Exposed Rebars (W=0.35)</span>
              </div>
            </div>
          </div>
        </aside>

        {/* Center Visualizer Panel */}
        <main className="image-viewer-container">
          {imagePreview ? (
            <div className="image-wrapper">
              <img 
                src={
                  viewMode === 'overlay' && inspectionResult?.overlay_image_base64
                    ? `data:image/jpeg;base64,${inspectionResult.overlay_image_base64}`
                    : imagePreview
                } 
                alt="Bridge Inspection" 
                className="preview-image"
              />
            </div>
          ) : (
            <div style={{ textAlign: 'center', color: 'var(--text-muted)' }}>
              <Eye size={48} style={{ opacity: 0.3, marginBottom: '12px' }} />
              <p>Upload a bridge image on the left panel to begin analysis.</p>
            </div>
          )}

          {imagePreview && (
            <div className="viewer-controls">
              <button 
                className={`status-pill ${viewMode === 'original' ? 'active' : ''}`}
                onClick={() => setViewMode('original')}
              >
                Original Image
              </button>
              <button 
                className={`status-pill ${viewMode === 'overlay' ? 'active' : ''}`}
                onClick={() => setViewMode('overlay')}
                disabled={!inspectionResult}
              >
                Defect Overlay
              </button>
            </div>
          )}
        </main>

        {/* Right Analytics Panel */}
        <aside className="panel right">
          <div className="panel-title">
            <ShieldAlert size={16} />
            <span>Condition & Risk Assessment</span>
          </div>

          {inspectionResult ? (
            <>
              {/* Risk Gauge Card */}
              <div className="card">
                <div className="risk-score-display">
                  <div>
                    <p style={{ fontSize: '11px', color: 'var(--text-muted)' }}>DEFECT RISK SCORE</p>
                    <div className="risk-number" style={{ color: inspectionResult.overall_risk_score >= 45 ? 'var(--cs4-severe)' : 'var(--cs1-good)' }}>
                      {inspectionResult.overall_risk_score}
                    </div>
                  </div>

                  <div className={`condition-badge cs-${inspectionResult.condition_rating}`}>
                    {inspectionResult.condition_rating} ({inspectionResult.condition_state})
                  </div>
                </div>

                {inspectionResult.co_occurrence_detected && (
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '12px', color: 'var(--cs3-poor)', marginTop: '8px', padding: '6px 8px', background: 'rgba(255, 159, 10, 0.1)', borderRadius: '6px', border: '1px solid rgba(255, 159, 10, 0.2)' }}>
                    <AlertTriangle size={14} />
                    <span>Compounding Co-occurrence Active (1.20x)</span>
                  </div>
                )}
              </div>

              {/* Prioritized Defect List */}
              <div className="card" style={{ flex: 1 }}>
                <div className="panel-title" style={{ fontSize: '13px' }}>
                  <CheckCircle2 size={14} />
                  <span>Prioritized Inspection List ({inspectionResult.total_defects_found})</span>
                </div>

                <div className="defect-list">
                  {inspectionResult.defects.map((def) => (
                    <div key={def.inspection_priority} className="defect-item">
                      <div className="defect-item-header">
                        <span className="defect-type">
                          #{def.inspection_priority} {def.defect_type}
                        </span>
                        <span className="priority-rank">Score: {def.risk_score}</span>
                      </div>
                      <p style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                        Area: {def.area_percentage}% | Confidence: {(def.confidence * 100).toFixed(0)}%
                      </p>
                    </div>
                  ))}
                </div>
              </div>

              {/* Action Button */}
              <button className="btn-primary" onClick={downloadReport}>
                <Download size={16} />
                <span>Export PDF Inspection Report</span>
              </button>
            </>
          ) : (
            <div className="card" style={{ textAlign: 'center', padding: '32px 16px' }}>
              <FileText size={32} style={{ opacity: 0.3, marginBottom: '8px' }} />
              <p style={{ fontSize: '13px', color: 'var(--text-muted)' }}>No inspection data yet.</p>
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
