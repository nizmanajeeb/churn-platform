import React from 'react';

export function RiskBadge({ band, probability }) {
  const normalizedBand = band ? band.toLowerCase() : 'low';
  let badgeClass = 'badge-low';
  if (normalizedBand === 'high') badgeClass = 'badge-high';
  else if (normalizedBand === 'medium') badgeClass = 'badge-medium';

  return (
    <span className={`badge ${badgeClass}`}>
      {band}
      {typeof probability === 'number' && ` ${(probability * 100).toFixed(0)}%`}
    </span>
  );
}

export function OrangeButton({ children, onClick, type = 'button', disabled = false, size = 'md', className = '', ...props }) {
  const sizeClass = size === 'sm' ? 'btn-sm' : '';
  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      className={`btn btn-orange ${sizeClass} ${className}`}
      {...props}
    >
      {children}
    </button>
  );
}

export function BorderedPanel({ title, subtitle, action, children, className = '', alt = false }) {
  return (
    <div className={`${alt ? 'panel-bordered-alt' : 'panel-bordered'} ${className}`}>
      {(title || action) && (
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '14px', borderBottom: '1px solid var(--border)', paddingBottom: '8px' }}>
          <div>
            {title && <h3 style={{ fontSize: '16px', textTransform: 'uppercase', letterSpacing: '0.04em' }}>{title}</h3>}
            {subtitle && <p className="label-mono" style={{ marginTop: '2px' }}>{subtitle}</p>}
          </div>
          {action && <div>{action}</div>}
        </div>
      )}
      {children}
    </div>
  );
}

export function KpiCard({ title, value, subtitle, icon: Icon, alert = false }) {
  return (
    <div className="panel-bordered" style={{ background: alert ? 'var(--surface-alt)' : 'var(--surface)' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
        <span className="label-mono">{title}</span>
        {Icon && <Icon size={20} strokeWidth={1.75} color="var(--ink)" />}
      </div>
      <div className="kpi-val" style={{ color: alert ? 'var(--accent-orange-dark)' : 'var(--ink)' }}>
        {value}
      </div>
      {subtitle && (
        <div style={{ fontSize: '11px', marginTop: '6px', color: 'var(--ink-muted)' }}>
          {subtitle}
        </div>
      )}
    </div>
  );
}
