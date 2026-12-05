import React, { useEffect, useState } from 'react';
import { Sliders, RotateCcw, AlertOctagon, ArrowRight } from 'lucide-react';
import { api } from '../api/client';
import { BorderedPanel, OrangeButton, RiskBadge } from './BaseComponents';
import { ErrorState } from './UIUtilities';

const CHANGEABLE_FIELDS = [
  {
    key: 'Contract',
    label: 'Contract',
    options: ['Month-to-month', 'One year', 'Two year'],
  },
  {
    key: 'InternetService',
    label: 'Internet Service',
    options: ['Fiber optic', 'DSL', 'No'],
  },
  {
    key: 'TechSupport',
    label: 'Tech Support',
    options: ['No', 'Yes', 'No internet service'],
  },
  {
    key: 'OnlineSecurity',
    label: 'Online Security',
    options: ['No', 'Yes', 'No internet service'],
  },
  {
    key: 'PaymentMethod',
    label: 'Payment Method',
    options: [
      'Electronic check',
      'Mailed check',
      'Bank transfer (automatic)',
      'Credit card (automatic)',
    ],
  },
  {
    key: 'PaperlessBilling',
    label: 'Paperless Billing',
    options: ['Yes', 'No'],
  },
];

export function WhatIfPanel({ customerId = null, baseAttributes }) {
  const [scenarios, setScenarios] = useState([]);
  const [draftValues, setDraftValues] = useState({});
  const [simResult, setSimResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [validationErrors, setValidationErrors] = useState([]);
  const [error, setError] = useState(null);

  // Sync draft dropdown values whenever the base customer attributes change
  useEffect(() => {
    if (!baseAttributes) return;
    const initial = {};
    CHANGEABLE_FIELDS.forEach((f) => {
      initial[f.key] = baseAttributes[f.key] ?? f.options[0];
    });
    setDraftValues(initial);
    setSimResult(null);
    setValidationErrors([]);
    setError(null);

    api
      .getWhatIfScenarios(customerId ? { customerId } : { attributes: baseAttributes })
      .then((res) => setScenarios(res.scenarios || []))
      .catch(() => setScenarios([]));
  }, [customerId, JSON.stringify(baseAttributes)]);

  const buildPayload = (valuesMap) => {
    const changes = {};
    CHANGEABLE_FIELDS.forEach((f) => {
      if (
        valuesMap[f.key] !== undefined &&
        String(valuesMap[f.key]) !== String(baseAttributes[f.key])
      ) {
        changes[f.key] = valuesMap[f.key];
      }
    });

    if (customerId) {
      return { customer_id: customerId, changes };
    }
    return {
      attributes: {
        ...baseAttributes,
        tenure: parseInt(baseAttributes.tenure, 10),
        SeniorCitizen: parseInt(baseAttributes.SeniorCitizen, 10),
        MonthlyCharges: parseFloat(baseAttributes.MonthlyCharges),
      },
      changes,
    };
  };

  const runSimulation = async (valuesMap = draftValues) => {
    setLoading(true);
    setValidationErrors([]);
    setError(null);
    try {
      const payload = buildPayload(valuesMap);
      const res = await api.simulateWhatIf(payload);
      setSimResult(res);
    } catch (err) {
      if (err.status === 422 && err.data?.errors) {
        setValidationErrors(err.data.errors);
        setSimResult(null);
      } else {
        setError(err);
      }
    } finally {
      setLoading(false);
    }
  };

  const handleFieldSelect = (fieldKey, value) => {
    const nextValues = { ...draftValues, [fieldKey]: value };
    setDraftValues(nextValues);
    runSimulation(nextValues);
  };

  const handleScenarioClick = (scenario) => {
    const nextValues = { ...draftValues, ...scenario.changes };
    setDraftValues(nextValues);
    runSimulation(nextValues);
  };

  const handleReset = () => {
    const initial = {};
    CHANGEABLE_FIELDS.forEach((f) => {
      initial[f.key] = baseAttributes[f.key] ?? f.options[0];
    });
    setDraftValues(initial);
    setValidationErrors([]);
    setError(null);
    setSimResult(null);
  };

  if (!baseAttributes) return null;

  const deltaPct = simResult ? (simResult.delta * 100).toFixed(1) : null;
  const isRiskUp = simResult && simResult.delta > 0;

  return (
    <BorderedPanel
      title="WHAT-IF SCENARIO SIMULATOR"
      subtitle="Test how plan or service adjustments change the model's predicted risk score"
      alt={true}
    >
      {/* Applicable One-Click Scenarios */}
      {scenarios.length > 0 && (
        <div style={{ marginBottom: '16px' }}>
          <div className="label-mono" style={{ marginBottom: '6px', fontSize: '10px' }}>
            ONE-CLICK RETENTION SCENARIOS
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
            {scenarios.map((s) => (
              <button
                key={s.id}
                type="button"
                className="btn btn-sm btn-yellow"
                disabled={loading}
                onClick={() => handleScenarioClick(s)}
              >
                <Sliders size={13} />
                <span>{s.label}</span>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Dropdown Controls for Changeable Fields */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))',
          gap: 'var(--space-3)',
          marginBottom: '16px',
        }}
      >
        {CHANGEABLE_FIELDS.map((field) => (
          <div key={field.key}>
            <label className="label-mono" style={{ fontSize: '10px' }}>
              {field.label}
            </label>
            <select
              className="select-mono"
              value={draftValues[field.key] ?? ''}
              onChange={(e) => handleFieldSelect(field.key, e.target.value)}
              disabled={loading}
            >
              {field.options.map((opt) => (
                <option key={opt} value={opt}>
                  {opt}
                </option>
              ))}
            </select>
          </div>
        ))}
      </div>

      {/* Action Buttons */}
      <div style={{ display: 'flex', gap: '10px', marginBottom: '16px' }}>
        <OrangeButton type="button" size="sm" onClick={() => runSimulation(draftValues)} disabled={loading}>
          <Sliders size={14} />
          <span>{loading ? 'Simulating...' : 'Run What-If'}</span>
        </OrangeButton>
        <button type="button" className="btn btn-sm" onClick={handleReset} disabled={loading}>
          <RotateCcw size={14} />
          <span>Reset</span>
        </button>
      </div>

      {/* Validation Errors (422) */}
      {validationErrors.length > 0 && (
        <div
          style={{
            background: '#FFF1EA',
            border: '2px solid var(--accent-orange)',
            padding: '10px 12px',
            marginBottom: '14px',
            fontSize: '12px',
          }}
        >
          <strong style={{ color: 'var(--accent-orange-dark)' }}>Inconsistent or Invalid Selection:</strong>
          <ul style={{ margin: '6px 0 0 18px' }}>
            {validationErrors.map((err, i) => (
              <li key={i}>
                <strong>{err.field}:</strong> {err.message}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Network / Server Error with Retry */}
      {error && (
        <div style={{ marginBottom: '14px' }}>
          <ErrorState error={error} retry={() => runSimulation(draftValues)} />
        </div>
      )}

      {/* Baseline vs Scenario Comparison */}
      {simResult && (
        <div
          className="panel-bordered"
          style={{
            background: 'var(--surface-card)',
            padding: 'var(--space-4)',
            marginBottom: '14px',
          }}
        >
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: '1fr auto 1fr auto',
              gap: 'var(--space-4)',
              alignItems: 'center',
            }}
          >
            <div>
              <div className="label-mono" style={{ fontSize: '10px' }}>BASELINE</div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginTop: '4px' }}>
                <span style={{ fontSize: '24px', fontWeight: '700' }}>
                  {(simResult.baseline.probability * 100).toFixed(1)}%
                </span>
                <RiskBadge band={simResult.baseline.risk_band} />
              </div>
            </div>

            <ArrowRight size={20} color="var(--ink)" />

            <div>
              <div className="label-mono" style={{ fontSize: '10px' }}>SCENARIO</div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginTop: '4px' }}>
                <span style={{ fontSize: '24px', fontWeight: '700' }}>
                  {(simResult.scenario.probability * 100).toFixed(1)}%
                </span>
                <RiskBadge band={simResult.scenario.risk_band} />
              </div>
            </div>

            <div
              style={{
                border: '2px solid var(--ink)',
                padding: '8px 14px',
                background: isRiskUp ? '#FFF1EA' : 'var(--surface)',
                textAlign: 'center',
              }}
            >
              <div className="label-mono" style={{ fontSize: '10px' }}>DELTA</div>
              <div
                style={{
                  fontSize: '20px',
                  fontWeight: '700',
                  color: isRiskUp ? 'var(--accent-orange-dark)' : 'var(--ink)',
                }}
              >
                {simResult.delta > 0 ? `+${deltaPct}%` : `${deltaPct}%`}
              </div>
            </div>
          </div>

          {simResult.warnings && simResult.warnings.length > 0 && (
            <div style={{ marginTop: '10px', fontSize: '11px', color: 'var(--ink-muted)' }}>
              {simResult.warnings.map((w, i) => (
                <div key={i}>Note: {w}</div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Required Non-Causal Caveat */}
      <div
        style={{
          background: 'var(--surface-card)',
          border: '1.5px solid var(--ink)',
          padding: '10px 12px',
          fontSize: '11px',
          display: 'flex',
          alignItems: 'flex-start',
          gap: '8px',
          lineHeight: 1.5,
        }}
      >
        <AlertOctagon size={16} color="var(--accent-orange-dark)" style={{ flexShrink: 0, marginTop: '2px' }} />
        <span>
          Shows how the model's score changes, based on patterns in past data. It does not prove that making the change would cause the customer to stay.
        </span>
      </div>
    </BorderedPanel>
  );
}
