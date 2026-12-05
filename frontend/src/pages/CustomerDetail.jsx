import React, { useEffect, useState } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import {
  ArrowLeft,
  Bookmark,
  BookmarkCheck,
  CheckCircle2,
  AlertCircle,
  Lightbulb,
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
  ReferenceLine,
} from 'recharts';
import { api } from '../api/client';
import { BorderedPanel, OrangeButton, RiskBadge } from '../components/BaseComponents';
import { Gauge, Skeleton, ErrorState } from '../components/UIUtilities';
import { WhatIfPanel } from '../components/WhatIfPanel';

export function CustomerDetail() {
  const { id } = useParams();
  const navigate = useNavigate();

  const [customer, setCustomer] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [isWatchlisted, setIsWatchlisted] = useState(false);

  const fetchDetail = async () => {
    try {
      setLoading(true);
      setError(null);
      const res = await api.getCustomerDetail(id);
      setCustomer(res);
      setIsWatchlisted(res.watchlisted);
    } catch (err) {
      setError(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchDetail();
  }, [id]);

  const handleToggleWatchlist = async () => {
    try {
      if (isWatchlisted) {
        await api.removeFromWatchlist(id);
        setIsWatchlisted(false);
      } else {
        await api.addToWatchlist(id);
        setIsWatchlisted(true);
      }
    } catch (err) {
      console.error('Watchlist toggle failed:', err);
    }
  };

  if (loading) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
        <Skeleton height="50px" width="200px" />
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 2fr', gap: 'var(--space-6)' }}>
          <Skeleton height="360px" />
          <Skeleton height="360px" />
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div>
        <button className="btn btn-sm" onClick={() => navigate('/customers')} style={{ marginBottom: '16px' }}>
          <ArrowLeft size={14} /> Back to Customers
        </button>
        <ErrorState error={error} retry={fetchDetail} />
      </div>
    );
  }

  const { attributes, probability, band, contributions, recommended_action } = customer;

  // Chart data formatting: positive delta increases risk, negative decreases
  const chartData = contributions.map((item) => ({
    feature: item.feature,
    value: Math.round(item.value * 100),
    sign: item.value >= 0 ? 'positive' : 'negative',
  }));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
      {/* Header bar: Back button + Title + Watchlist */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <button className="btn btn-sm" onClick={() => navigate('/customers')}>
            <ArrowLeft size={14} /> Back
          </button>
          <div>
            <h1 style={{ fontSize: '22px' }}>CUSTOMER RISK REPORT: {id}</h1>
            <p className="label-mono">Individual Diagnostic & Counterfactual Attribution</p>
          </div>
        </div>

        {/* Watchlist toggle */}
        <button
          onClick={handleToggleWatchlist}
          className={`btn btn-sm ${isWatchlisted ? 'btn-yellow' : ''}`}
        >
          {isWatchlisted ? (
            <>
              <BookmarkCheck size={16} fill="var(--ink)" />
              <span>Watchlisted</span>
            </>
          ) : (
            <>
              <Bookmark size={16} />
              <span>Add to Watchlist</span>
            </>
          )}
        </button>
      </div>

      {/* Top Grid: Probability Gauge & Action Recommendation */}
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(280px, 1fr) 2fr', gap: 'var(--space-6)' }}>
        
        {/* Risk Gauge Panel */}
        <BorderedPanel title="CHURN RISK SCORE">
          <div style={{ padding: 'var(--space-4) 0', display: 'flex', justifyContent: 'center' }}>
            <Gauge probability={probability} threshold={0.25} size={180} />
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: '12px', borderTop: '1px solid var(--border)', paddingTop: '8px' }}>
            <span className="label-mono">Classification:</span>
            <RiskBadge band={band} />
          </div>
        </BorderedPanel>

        {/* Recommended Action Box */}
        <div
          className="panel-bordered"
          style={{
            background: 'var(--surface-alt)',
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'space-between',
          }}
        >
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '12px' }}>
              <Lightbulb size={22} color="var(--accent-orange-dark)" />
              <h3 style={{ fontSize: '16px', textTransform: 'uppercase' }}>RECOMMENDED RETENTION PLAYBOOK</h3>
            </div>
            <div
              style={{
                background: 'var(--surface-card)',
                border: '2px solid var(--ink)',
                padding: 'var(--space-4)',
                fontSize: '14px',
                lineHeight: 1.6,
                fontWeight: '700',
              }}
            >
              {recommended_action}
            </div>
          </div>
          <div style={{ marginTop: '16px', fontSize: '11px', color: 'var(--ink-muted)' }}>
            * Prescribed rule-based action derived from top risk drivers and contract economics.
          </div>
        </div>
      </div>

      {/* Contribution Bar Chart (orange positive, ink negative) */}
      <BorderedPanel
        title="COUNTERFACTUAL FEATURE CONTRIBUTIONS"
        subtitle="Marginal probability shift compared to cohort baseline"
      >
        <div style={{ height: '240px', width: '100%' }}>
          <ResponsiveContainer>
            <BarChart
              data={chartData}
              layout="vertical"
              margin={{ top: 10, right: 30, left: 60, bottom: 10 }}
            >
              <XAxis
                type="number"
                tickFormatter={(v) => `${v > 0 ? '+' : ''}${v}%`}
                stroke="var(--ink)"
                tick={{ fontFamily: 'var(--font-mono)', fontSize: 11 }}
              />
              <YAxis
                type="category"
                dataKey="feature"
                stroke="var(--ink)"
                tick={{ fontFamily: 'var(--font-mono)', fontSize: 11 }}
              />
              <Tooltip
                formatter={(val) => [`${val > 0 ? '+' : ''}${val}%`, 'Risk Shift']}
                contentStyle={{ background: 'var(--surface-card)', border: '2px solid var(--ink)', fontFamily: 'var(--font-mono)', fontSize: 12 }}
              />
              <ReferenceLine x={0} stroke="var(--ink)" strokeWidth={1.5} />
              <Bar dataKey="value" stroke="var(--ink)" strokeWidth={1.5}>
                {chartData.map((entry, index) => (
                  <Cell
                    key={`cell-${index}`}
                    fill={entry.value >= 0 ? 'var(--accent-orange)' : 'var(--ink)'}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div style={{ display: 'flex', gap: '16px', marginTop: '12px', fontSize: '11px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <div style={{ width: '12px', height: '12px', background: 'var(--accent-orange)', border: '1px solid var(--ink)' }} />
            <span>Orange: Value increases churn risk</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <div style={{ width: '12px', height: '12px', background: 'var(--ink)', border: '1px solid var(--ink)' }} />
            <span>Ink: Value reduces churn risk</span>
          </div>
        </div>
      </BorderedPanel>

      {/* What-If Simulator */}
      <WhatIfPanel customerId={id} baseAttributes={attributes} />

      {/* Customer Full Attributes Table */}
      <BorderedPanel title="CUSTOMER ATTRIBUTES PROFILE" subtitle="Complete raw subscription parameters">
        <div className="table-container">
          <table className="neo-table">
            <thead>
              <tr>
                <th>Attribute Field</th>
                <th>Recorded Value</th>
                <th>Attribute Field</th>
                <th>Recorded Value</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Contract</strong></td>
                <td><span className="underlined-val">{attributes.Contract}</span></td>
                <td><strong>Internet Service</strong></td>
                <td>{attributes.InternetService}</td>
              </tr>
              <tr>
                <td><strong>Tenure</strong></td>
                <td>{attributes.tenure} months</td>
                <td><strong>Payment Method</strong></td>
                <td>{attributes.PaymentMethod}</td>
              </tr>
              <tr>
                <td><strong>Monthly Charges</strong></td>
                <td>${attributes.MonthlyCharges?.toFixed(2)}</td>
                <td><strong>Total Charges</strong></td>
                <td>${attributes.TotalCharges}</td>
              </tr>
              <tr>
                <td><strong>Phone Service</strong></td>
                <td>{attributes.PhoneService}</td>
                <td><strong>Multiple Lines</strong></td>
                <td>{attributes.MultipleLines}</td>
              </tr>
              <tr>
                <td><strong>Online Security</strong></td>
                <td>{attributes.OnlineSecurity}</td>
                <td><strong>Online Backup</strong></td>
                <td>{attributes.OnlineBackup}</td>
              </tr>
              <tr>
                <td><strong>Device Protection</strong></td>
                <td>{attributes.DeviceProtection}</td>
                <td><strong>Tech Support</strong></td>
                <td>{attributes.TechSupport}</td>
              </tr>
              <tr>
                <td><strong>Streaming TV</strong></td>
                <td>{attributes.StreamingTV}</td>
                <td><strong>Streaming Movies</strong></td>
                <td>{attributes.StreamingMovies}</td>
              </tr>
              <tr>
                <td><strong>Paperless Billing</strong></td>
                <td>{attributes.PaperlessBilling}</td>
                <td><strong>Senior Citizen</strong></td>
                <td>{attributes.SeniorCitizen === 1 || attributes.SeniorCitizen === 'Yes' ? 'Yes' : 'No'}</td>
              </tr>
              <tr>
                <td><strong>Partner</strong></td>
                <td>{attributes.Partner}</td>
                <td><strong>Dependents</strong></td>
                <td>{attributes.Dependents}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </BorderedPanel>
    </div>
  );
}
