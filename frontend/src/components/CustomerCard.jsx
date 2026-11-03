import React from 'react';
import { Bookmark, BookmarkCheck, ChevronRight } from 'lucide-react';
import { RiskBadge, OrangeButton } from './BaseComponents';

export function CustomerCard({ customer, onSelect, onToggleWatchlist, isWatchlisted = false }) {
  const {
    customer_id,
    churn_probability,
    risk_band,
    contract,
    internet_service,
    tenure,
    monthly_charges,
    top_drivers = [],
  } = customer;

  const pct = Math.round(churn_probability * 100);

  let bandBg = 'var(--surface-alt)';
  if (risk_band === 'High') bandBg = 'var(--accent-orange)';
  else if (risk_band === 'Medium') bandBg = 'var(--accent-yellow)';

  return (
    <div
      className="panel-bordered"
      style={{
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'space-between',
        transition: 'transform 100ms ease, box-shadow 100ms ease',
      }}
    >
      <div>
        {/* Top Header: ID + Watchlist bookmark */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            {/* Risk tile */}
            <div
              style={{
                background: bandBg,
                border: '2px solid var(--ink)',
                padding: '4px 8px',
                fontWeight: '700',
                fontSize: '14px',
                lineHeight: 1,
              }}
            >
              {pct}%
            </div>
            <div>
              <div style={{ fontWeight: '700', fontSize: '14px' }}>{customer_id}</div>
              <div className="label-mono" style={{ fontSize: '10px' }}>{risk_band} RISK</div>
            </div>
          </div>

          <button
            onClick={() => onToggleWatchlist?.(customer_id, !isWatchlisted)}
            title={isWatchlisted ? 'Remove from Watchlist' : 'Add to Watchlist'}
            style={{
              background: 'transparent',
              border: 'none',
              cursor: 'pointer',
              padding: '4px',
              display: 'flex',
              alignItems: 'center',
            }}
          >
            {isWatchlisted ? (
              <BookmarkCheck size={20} strokeWidth={2} color="var(--accent-orange-dark)" fill="var(--accent-orange)" />
            ) : (
              <Bookmark size={20} strokeWidth={1.75} color="var(--ink)" />
            )}
          </button>
        </div>

        {/* Customer Attributes */}
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px', fontSize: '12px', marginBottom: '14px', background: 'var(--surface-card)', padding: '8px', border: '1px solid var(--ink)' }}>
          <div>
            <span style={{ color: 'var(--ink-muted)' }}>Contract:</span>{' '}
            <span className="underlined-val" style={{ fontWeight: '700' }}>{contract}</span>
          </div>
          <div>
            <span style={{ color: 'var(--ink-muted)' }}>Tenure:</span>{' '}
            <span style={{ fontWeight: '700' }}>{tenure} mos</span>
          </div>
          <div>
            <span style={{ color: 'var(--ink-muted)' }}>Internet:</span>{' '}
            <span style={{ fontWeight: '700' }}>{internet_service}</span>
          </div>
          <div>
            <span style={{ color: 'var(--ink-muted)' }}>Charge:</span>{' '}
            <span style={{ fontWeight: '700' }}>${monthly_charges.toFixed(2)}/mo</span>
          </div>
        </div>

        {/* Top 3 Drivers */}
        <div style={{ marginBottom: '14px' }}>
          <div className="label-mono" style={{ fontSize: '10px', marginBottom: '4px' }}>Top Risk Drivers</div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '3px' }}>
            {top_drivers.slice(0, 3).map((driver, idx) => (
              <div
                key={idx}
                style={{
                  fontSize: '11px',
                  background: 'var(--surface-alt)',
                  padding: '3px 6px',
                  borderLeft: '3px solid var(--ink)',
                  whiteSpace: 'nowrap',
                  overflow: 'hidden',
                  textOverflow: 'ellipsis',
                }}
              >
                {driver}
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Action Button */}
      <OrangeButton
        size="sm"
        onClick={() => onSelect(customer_id)}
        style={{ width: '100%', justifyContent: 'space-between' }}
      >
        <span>View Risk Report</span>
        <ChevronRight size={16} />
      </OrangeButton>
    </div>
  );
}
