import React from 'react';
import { AlertCircle, AlertTriangle, FileUp, Inbox } from 'lucide-react';
import { OrangeButton } from './BaseComponents';

export function TabPills({ tabs, activeTab, onChange }) {
  return (
    <div className="pill-container" role="tablist">
      {tabs.map((tab) => {
        const id = typeof tab === 'object' ? tab.id : tab;
        const label = typeof tab === 'object' ? tab.label : tab;
        const count = typeof tab === 'object' ? tab.count : null;
        const isActive = activeTab === id;

        return (
          <button
            key={id}
            role="tab"
            aria-selected={isActive}
            className={`pill-btn ${isActive ? 'active' : ''}`}
            onClick={() => onChange(id)}
          >
            {label}
            {count !== null && count !== undefined && (
              <span style={{ marginLeft: '6px', opacity: 0.8 }}>({count})</span>
            )}
          </button>
        );
      })}
    </div>
  );
}

export function Gauge({ probability, threshold = 0.25, size = 160 }) {
  const pct = Math.round(probability * 100);
  const threshPct = Math.round(threshold * 100);
  const isHigh = probability >= threshold;
  const isMed = probability >= threshold * 0.5 && !isHigh;

  const strokeColor = isHigh ? 'var(--accent-orange)' : isMed ? 'var(--accent-yellow)' : 'var(--surface-alt)';
  const radius = 60;
  const stroke = 12;
  const normalizedRadius = radius - stroke * 2;
  const circumference = normalizedRadius * 2 * Math.PI;
  const strokeDashoffset = circumference - (probability * circumference);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', position: 'relative' }}>
      <svg height={size} width={size} viewBox="0 0 120 120" style={{ transform: 'rotate(-90deg)' }}>
        {/* Track */}
        <circle
          stroke="var(--surface-alt)"
          fill="transparent"
          strokeWidth={stroke}
          r={normalizedRadius}
          cx="60"
          cy="60"
        />
        {/* Value */}
        <circle
          stroke={strokeColor}
          fill="transparent"
          strokeWidth={stroke}
          strokeDasharray={`${circumference} ${circumference}`}
          style={{ strokeDashoffset, transition: 'stroke-dashoffset 0.5s ease-in-out' }}
          r={normalizedRadius}
          cx="60"
          cy="60"
        />
      </svg>
      {/* Centered label */}
      <div style={{ position: 'absolute', top: '50%', left: '50%', transform: 'translate(-50%, -50%)', textAlign: 'center' }}>
        <div style={{ fontSize: '26px', fontWeight: '700', lineHeight: 1 }}>{pct}%</div>
        <div className="label-mono" style={{ fontSize: '10px', marginTop: '2px' }}>
          {isHigh ? 'HIGH RISK' : isMed ? 'MEDIUM RISK' : 'LOW RISK'}
        </div>
      </div>
      <div className="label-mono" style={{ marginTop: '8px', fontSize: '10px' }}>
        Threshold: {threshPct}%
      </div>
    </div>
  );
}

export function Skeleton({ height = '40px', width = '100%', style = {} }) {
  return (
    <div
      className="skeleton-box"
      style={{ height, width, borderRadius: 'var(--border-radius)', ...style }}
    />
  );
}

export function EmptyState({ message = 'No records match your query.', action, icon: Icon = Inbox }) {
  return (
    <div
      className="panel-bordered-alt"
      style={{
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 'var(--space-8) var(--space-4)',
        textAlign: 'center',
        minHeight: '200px',
      }}
    >
      <Icon size={36} strokeWidth={1.5} color="var(--ink-muted)" style={{ marginBottom: '12px' }} />
      <p style={{ fontWeight: '700', fontSize: '15px', marginBottom: '8px' }}>No Data Available</p>
      <p style={{ color: 'var(--ink-muted)', fontSize: '12px', maxWidth: '360px', marginBottom: '16px' }}>
        {message}
      </p>
      {action}
    </div>
  );
}

export function ErrorState({ error, retry }) {
  return (
    <div
      className="panel-bordered"
      style={{
        background: '#FFF1EA',
        borderColor: 'var(--accent-orange)',
        padding: 'var(--space-6)',
        display: 'flex',
        alignItems: 'flex-start',
        gap: 'var(--space-4)',
      }}
    >
      <AlertTriangle size={24} color="var(--accent-orange-dark)" />
      <div>
        <h4 style={{ color: 'var(--accent-orange-dark)', marginBottom: '4px' }}>An Error Occurred</h4>
        <p style={{ fontSize: '12px', color: 'var(--ink)', marginBottom: '12px' }}>
          {error?.message || error || 'Unable to fetch data from the server.'}
        </p>
        {retry && (
          <OrangeButton size="sm" onClick={retry}>
            Retry Request
          </OrangeButton>
        )}
      </div>
    </div>
  );
}

export function FileDropzone({ onFileSelected, loading = false }) {
  const [dragOver, setDragOver] = React.useState(false);
  const inputRef = React.useRef(null);

  const handleDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      onFileSelected(e.dataTransfer.files[0]);
    }
  };

  return (
    <div
      onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
      onDragLeave={() => setDragOver(false)}
      onDrop={handleDrop}
      onClick={() => inputRef.current?.click()}
      style={{
        border: '2px dashed var(--ink)',
        background: dragOver ? 'var(--accent-yellow)' : 'var(--surface-alt)',
        padding: 'var(--space-8) var(--space-4)',
        textAlign: 'center',
        cursor: 'pointer',
        transition: 'background 100ms ease',
      }}
    >
      <input
        type="file"
        ref={inputRef}
        accept=".csv"
        style={{ display: 'none' }}
        onChange={(e) => {
          if (e.target.files?.[0]) onFileSelected(e.target.files[0]);
        }}
      />
      <FileUp size={36} strokeWidth={1.5} color="var(--ink)" style={{ margin: '0 auto 12px auto' }} />
      <p style={{ fontWeight: '700', fontSize: '14px', marginBottom: '4px' }}>
        {loading ? 'Processing CSV...' : 'Drag and Drop CSV File Here'}
      </p>
      <p style={{ fontSize: '11px', color: 'var(--ink-muted)' }}>
        or click to browse files (max 10MB)
      </p>
    </div>
  );
}

export function DataTable({ columns, data, keyField = 'id' }) {
  return (
    <div className="table-container">
      <table className="neo-table">
        <thead>
          <tr>
            {columns.map((col, idx) => (
              <th key={idx} style={col.style}>
                {col.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {data.length === 0 ? (
            <tr>
              <td colSpan={columns.length} style={{ textAlign: 'center', padding: '24px' }}>
                No records available.
              </td>
            </tr>
          ) : (
            data.map((row, rowIdx) => (
              <tr key={row[keyField] || rowIdx}>
                {columns.map((col, colIdx) => (
                  <td key={colIdx} style={col.style}>
                    {col.render ? col.render(row) : row[col.accessor]}
                  </td>
                ))}
              </tr>
            ))
          )}
        </tbody>
      </table>
    </div>
  );
}
