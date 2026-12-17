import React, { useState, useEffect, useRef } from 'react';
import { Upload, Download, Activity, ShieldAlert, Cpu, Eye, FileText, CheckCircle2, Layers, AlertTriangle, Target, Crosshair } from 'lucide-react';

const CLASS_COLORS = {
  ExposedRebars: '#af52de',
  Spalling: '#ffcc00',
  Crack: '#ff3b30',
  Rust: '#ff9500',
  ACrack: '#ff2d55',
  Efflorescence: '#c8f0ff',
  Hollowareas: '#00b4ff',
  Cavity: '#ff00b4',
  Rockpocket: '#ffa078',
  WConccor: '#3278c8',
  Wetspot: '#0078ff',
  Weathering: '#8cb48c',
  Restformwork: '#b4b4b4',
  Graffiti: '#b400ff',
  Vegetation: '#3cc83c',
  Bearing: '#64dcff',
  EJoint: '#78ffdc',
  Drainage: '#78a0ff',
  JTape: '#ffdcc8',
  PEquipment: '#c8a0a0',
};

const DEFECT_LEGEND = [
  { name: 'ExposedRebars', label: 'Exposed Rebars', weight: '0.35' },
  { name: 'Spalling', label: 'Spalling', weight: '0.30' },
  { name: 'Hollowareas', label: 'Hollow Areas', weight: '0.28' },
  { name: 'Cavity', label: 'Cavity', weight: '0.28' },
  { name: 'WConccor', label: 'Washout / Conc. Corr.', weight: '0.26' },
  { name: 'ACrack', label: 'Alligator Crack', weight: '0.24' },
  { name: 'Crack', label: 'Crack', weight: '0.20' },
  { name: 'Rockpocket', label: 'Rockpocket', weight: '0.18' },
  { name: 'Rust', label: 'Rust', weight: '0.15' },
  { name: 'Efflorescence', label: 'Efflorescence', weight: '0.12' },
  { name: 'Wetspot', label: 'Wetspot', weight: '0.12' },
  { name: 'Vegetation', label: 'Vegetation', weight: '0.10' },
  { name: 'Weathering', label: 'Weathering', weight: '0.08' },
  { name: 'Restformwork', label: 'Restformwork', weight: '0.06' },
  { name: 'Graffiti', label: 'Graffiti', weight: '0.02' },
];

export default function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [inspectionResult, setInspectionResult] = useState(null);
  const [viewMode, setViewMode] = useState('overlay'); // 'original', 'overlay'
  const [healthStatus, setHealthStatus] = useState(null);

  // Interactive Graphical Overlay State
  const [activeDefectRank, setActiveDefectRank] = useState(null);
  const [mouseCoords, setMouseCoords] = useState(null); // { realX, realY, clientX, clientY }
  const [showCoords, setShowCoords] = useState(true);
  const [imgDims, setImgDims] = useState({ width: 0, height: 0 });
  const imgRef = useRef(null);
  const canvasContainerRef = useRef(null);

  const syncImgDims = () => {
    if (imgRef.current) {
      setImgDims({
        width: imgRef.current.clientWidth,
        height: imgRef.current.clientHeight,
      });
    }
  };

  // Check Backend Health on Mount
  useEffect(() => {
    fetch('/api/health')
      .then(async (res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then(data => setHealthStatus(data))
      .catch(err => console.log('Backend health check warning:', err));
  }, []);

  useEffect(() => {
    window.addEventListener('resize', syncImgDims);
    return () => window.removeEventListener('resize', syncImgDims);
  }, []);

  useEffect(() => {
    return () => {
      if (imagePreview) URL.revokeObjectURL(imagePreview);
    };
  }, [imagePreview]);

  // Handle File Upload
  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setImagePreview(URL.createObjectURL(file));
      setInspectionResult(null);
      setActiveDefectRank(null);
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
      if (!res.ok) {
        let detail = `Inspection request failed (${res.status}).`;
        try {
          const errBody = await res.json();
          if (errBody?.detail) detail = errBody.detail;
        } catch (_) {}
        throw new Error(detail);
      }
      const data = await res.json();
      setInspectionResult(data);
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
      if (!res.ok) {
        let detail = `Report generation failed (${res.status}).`;
        try {
          const errBody = await res.json();
          if (errBody?.detail) detail = errBody.detail;
        } catch (_) {}
        throw new Error(detail);
      }
      const blob = await res.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `inspection_report_${Date.now()}.pdf`;
      a.click();
      setTimeout(() => window.URL.revokeObjectURL(url), 1000);
    } catch (err) {
      alert('Failed to generate PDF report: ' + err.message);
    }
  };

  // Real-Time Mouse Coordinate Tracking on Image Panel
  const handleMouseMove = (e) => {
    if (!imgRef.current || !inspectionResult) return;

    const rect = imgRef.current.getBoundingClientRect();
    const containerRect = canvasContainerRef.current.getBoundingClientRect();
    const clientX = e.clientX - rect.left;
    const clientY = e.clientY - rect.top;

    if (clientX < 0 || clientY < 0 || clientX > rect.width || clientY > rect.height) {
      setMouseCoords(null);
      return;
    }

    const origW = inspectionResult.image_width || imgRef.current.naturalWidth || 640;
    const origH = inspectionResult.image_height || imgRef.current.naturalHeight || 640;

    const realX = (clientX / rect.width) * origW;
    const realY = (clientY / rect.height) * origH;

    setMouseCoords({
      realX: realX.toFixed(1),
      realY: realY.toFixed(1),
      normX: (clientX / rect.width * 100).toFixed(1),
      normY: (clientY / rect.height * 100).toFixed(1),
      dispX: clientX,
      dispY: clientY,
      tooltipLeft: e.clientX - containerRect.left,
      tooltipTop: e.clientY - containerRect.top,
    });
  };

  const handleMouseLeave = () => {
    setMouseCoords(null);
  };

  // Render SVG Defect Regions
  const renderSVGOverlay = () => {
    if (!inspectionResult || !imgRef.current) return null;

    const origW = inspectionResult.image_width || imgRef.current.naturalWidth || 640;
    const origH = inspectionResult.image_height || imgRef.current.naturalHeight || 640;

    const dispW = imgDims.width || imgRef.current.clientWidth;
    const dispH = imgDims.height || imgRef.current.clientHeight;

    if (!dispW || !dispH) return null;

    const scaleX = dispW / origW;
    const scaleY = dispH / origH;

    return (
      <svg className="interactive-overlay-svg" viewBox={`0 0 ${dispW} ${dispH}`}>
        {/* Render Defect Regions (Bounding Box & Centroid Dots) */}
        {inspectionResult.defects.map((d) => {
          const rank = d.inspection_priority;
          const isActive = activeDefectRank === rank;
          const color = CLASS_COLORS[d.defect_type] || 'var(--accent-cyan)';

          const bbox = d.bounding_box || {};
          const bx = (bbox.x || 0) * scaleX;
          const by = (bbox.y || 0) * scaleY;
          const bw = (bbox.width || 0) * scaleX;
          const bh = (bbox.height || 0) * scaleY;

          const cx = (d.centroid?.x || 0) * scaleX;
          const cy = (d.centroid?.y || 0) * scaleY;

          return (
            <g 
              key={rank}
              onMouseEnter={() => setActiveDefectRank(rank)}
              onMouseLeave={() => setActiveDefectRank(null)}
            >
              {/* Bounding Box Outline */}
              <rect
                className={`defect-bbox ${isActive ? 'active' : ''}`}
                x={bx}
                y={by}
                width={bw}
                height={bh}
                fill={color}
                fillOpacity={isActive ? 0.25 : 0.08}
                stroke={color}
                strokeWidth={isActive ? 3 : 1.5}
                strokeDasharray={isActive ? 'none' : '4,4'}
                rx={4}
              />

              {/* Pulsing Centroid Ring */}
              {isActive && (
                <circle
                  cx={cx}
                  cy={cy}
                  r={14}
                  fill="none"
                  stroke={color}
                  strokeWidth={2}
                  className="pulse-ring-anim"
                />
              )}

              {/* Centroid Dot Target */}
              <circle
                className={`centroid-dot ${isActive ? 'active' : ''}`}
                cx={cx}
                cy={cy}
                r={isActive ? 7 : 4.5}
                fill={color}
                stroke="#ffffff"
                strokeWidth={1.5}
              />

              {/* Target Rank Label Chip */}
              <g transform={`translate(${cx + 8}, ${cy - 8})`}>
                <rect
                  x={-3}
                  y={-12}
                  width={24}
                  height={15}
                  fill="rgba(10, 13, 20, 0.85)"
                  stroke={color}
                  strokeWidth={1}
                  rx={3}
                />
                <text
                  x={9}
                  y={-1}
                  fill="#ffffff"
                  fontSize="10"
                  fontWeight="700"
                  textAnchor="middle"
                  fontFamily="sans-serif"
                >
                  #{rank}
                </text>
              </g>
            </g>
          );
        })}
      </svg>
    );
  };

  // Find Currently Hovered Defect
  const activeDefect = inspectionResult?.defects?.find(d => d.inspection_priority === activeDefectRank);

  return (
    <div className="app-container">
      {/* App Header */}
      <header className="app-header">
        <div className="header-brand">
          <div className="brand-icon" style={{ fontSize: '14px', letterSpacing: '-0.5px' }}>KCI</div>
          <div className="brand-text">
            <h1>Kandhari Construction Intelligence</h1>
            <p style={{ fontSize: '11px', color: 'var(--text-muted)' }}>AI Infrastructure Defect Detection & Risk Assessment Platform</p>
          </div>
        </div>

        <div className="header-status">
          <div className="status-pill">
            <Cpu size={14} className="text-cyan" />
            <span>
              {healthStatus
                ? (healthStatus.gpu_available ? `GPU: ${healthStatus.gpu_name}` : 'Compute: CPU')
                : 'Compute: Offline'}
            </span>
          </div>
          <div className="status-pill">
            <Activity size={14} />
            <span>
              {healthStatus?.architecture
                ? `${healthStatus.architecture}-${healthStatus.encoder_name} (${healthStatus.num_classes || 20} cls)`
                : 'FPN-EfficientNet-B4'}
            </span>
          </div>
          <div className="status-pill">
            <div className={`status-dot ${healthStatus ? 'active' : ''}`} />
            <span>{healthStatus?.status === 'online' ? 'API Ready' : 'Connecting...'}</span>
          </div>
        </div>
      </header>

      {/* Main Dashboard Grid */}
      <div className="dashboard-grid">
        {/* Left Control Panel */}
        <aside className="panel">
          <div className="panel-title">
            <Upload size={16} />
            <span>Inspection Source</span>
          </div>

          <div className="card">
            <label className="dropzone">
              <input type="file" accept="image/*" onChange={handleFileChange} style={{ display: 'none' }} />
              <Upload size={28} color="var(--accent-cyan)" />
              <p>Drag & Drop Bridge Image<br /><span style={{ fontSize: '11px' }}>or click to browse</span></p>
            </label>

            <button 
              className="btn-primary" 
              onClick={runInspection} 
              disabled={!selectedFile || loading}
            >
              {loading ? <Activity className="animate-spin" size={16} /> : <ShieldAlert size={16} />}
              <span>{loading ? 'Analyzing Defect Segmentation...' : 'Analyze Image'}</span>
            </button>
          </div>

          {/* Class Legend */}
          <div className="card">
            <div className="panel-title" style={{ fontSize: '13px' }}>
              <Layers size={14} />
              <span>Target Defect Legend (15 Defects)</span>
            </div>

            {DEFECT_LEGEND.map((item) => (
              <div className="class-filter-item" key={item.name}>
                <div className="class-badge">
                  <div className="color-indicator" style={{ background: CLASS_COLORS[item.name] }} />
                  <span>{item.label}</span>
                </div>
                <span className="priority-rank">Severity {item.weight}</span>
              </div>
            ))}
          </div>
        </aside>

        {/* Center Viewer */}
        <main className="center-viewer">
          {imagePreview ? (
            <div 
              className="canvas-container" 
              ref={canvasContainerRef}
              onMouseMove={handleMouseMove}
              onMouseLeave={handleMouseLeave}
            >
              {/* Real-Time Live Coordinate Badge */}
              {showCoords && mouseCoords && (
                <div className="coord-tracker-badge">
                  <Crosshair size={12} color="var(--accent-cyan)" />
                  <span>X: {mouseCoords.realX} px | Y: {mouseCoords.realY} px</span>
                </div>
              )}

              {/* Main Image View */}
              <img 
                ref={imgRef}
                onLoad={syncImgDims}
                src={
                  viewMode === 'overlay' && inspectionResult?.overlay_image_base64
                    ? `data:image/jpeg;base64,${inspectionResult.overlay_image_base64}`
                    : imagePreview
                } 
                alt="Bridge Inspection" 
              />

              {/* Interactive Graphical SVG Overlay */}
              {renderSVGOverlay()}

              {/* Dynamic Floating Glassmorphism Tooltip */}
              {activeDefect && mouseCoords && (
                <div 
                  className="spatial-tooltip"
                  style={{
                    left: `${mouseCoords.tooltipLeft}px`,
                    top: `${mouseCoords.tooltipTop}px`,
                  }}
                >
                  <div className="spatial-tooltip-header">
                    <span className="defect-badge" style={{ color: CLASS_COLORS[activeDefect.defect_type] || 'var(--accent-cyan)' }}>
                      #{activeDefect.inspection_priority} {activeDefect.defect_type}
                    </span>
                    <span className="priority-rank" style={{ fontSize: '10px' }}>
                      W={activeDefect.severity_weight}
                    </span>
                  </div>

                  <div className="spatial-tooltip-row">
                    <span>Centroid (X, Y):</span>
                    <span className="val">({activeDefect.centroid?.x}, {activeDefect.centroid?.y})</span>
                  </div>

                  <div className="spatial-tooltip-row">
                    <span>Bounding Box:</span>
                    <span className="val">[{activeDefect.bounding_box?.width} × {activeDefect.bounding_box?.height} px]</span>
                  </div>

                  <div className="spatial-tooltip-row">
                    <span>Defect Area:</span>
                    <span className="val">{activeDefect.area_percentage}%</span>
                  </div>

                  <div className="spatial-tooltip-row">
                    <span>Region Risk Score:</span>
                    <span className="val" style={{ color: activeDefect.risk_score >= 30 ? 'var(--cs4-severe)' : 'var(--accent-cyan)' }}>
                      {activeDefect.risk_score} / 100
                    </span>
                  </div>

                  <div className="spatial-tooltip-row">
                    <span>Model Confidence:</span>
                    <span className="val">{(activeDefect.confidence * 100).toFixed(0)}%</span>
                  </div>
                </div>
              )}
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

              {inspectionResult && (
                <button
                  className={`status-pill ${showCoords ? 'active' : ''}`}
                  onClick={() => setShowCoords(!showCoords)}
                  style={{ fontSize: '11px' }}
                >
                  <Target size={12} />
                  <span>{showCoords ? 'Coords ON' : 'Coords OFF'}</span>
                </button>
              )}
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
                    <div
                      className="risk-number"
                      style={{
                        color:
                          inspectionResult.overall_risk_score >= 75
                            ? 'var(--cs4-severe)'
                            : inspectionResult.overall_risk_score >= 45
                              ? 'var(--cs3-poor)'
                              : inspectionResult.overall_risk_score >= 20
                                ? 'var(--cs2-fair)'
                                : 'var(--cs1-good)',
                      }}
                    >
                      {inspectionResult.overall_risk_score}
                    </div>
                  </div>

                  <div className={`condition-badge cs-${inspectionResult.condition_rating}`}>
                    {inspectionResult.condition_rating} ({inspectionResult.condition_state})
                  </div>
                </div>

                {inspectionResult.co_occurrence_detected && (
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '12px', color: 'var(--cs3-poor)' }}>
                    <AlertTriangle size={14} />
                    <span>Compounding Defects Active (1.20x multiplier)</span>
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
                  {inspectionResult.defects.map((def) => {
                    const isHovered = activeDefectRank === def.inspection_priority;
                    const color = CLASS_COLORS[def.defect_type] || 'var(--accent-cyan)';

                    return (
                      <div 
                        key={def.inspection_priority} 
                        className={`defect-item ${isHovered ? 'active-hover' : ''}`}
                        onMouseEnter={() => setActiveDefectRank(def.inspection_priority)}
                        onMouseLeave={() => setActiveDefectRank(null)}
                      >
                        <div className="defect-item-header">
                          <span className="defect-type" style={{ color: isHovered ? color : 'var(--text-main)' }}>
                            <div className="color-indicator" style={{ background: color }} />
                            #{def.inspection_priority} {def.defect_type}
                          </span>
                          <span className="priority-rank">Score: {def.risk_score}</span>
                        </div>
                        <p style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                          Centroid: ({def.centroid?.x}, {def.centroid?.y}) | Area: {def.area_percentage}%
                        </p>
                      </div>
                    );
                  })}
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
