import React, { useState } from 'react';
import {
  Sparkles,
  Upload,
  Download,
  AlertCircle,
  CheckCircle,
  FileText,
  Lightbulb,
} from 'lucide-react';
import { api } from '../api/client';
import { BorderedPanel, OrangeButton, RiskBadge } from '../components/BaseComponents';
import { TabPills, FileDropzone, DataTable, ErrorState } from '../components/UIUtilities';
import { WhatIfPanel } from '../components/WhatIfPanel';

const DEFAULT_CUSTOMER = {
  gender: 'Female',
  SeniorCitizen: 0,
  Partner: 'Yes',
  Dependents: 'No',
  tenure: 6,
  PhoneService: 'Yes',
  MultipleLines: 'No',
  InternetService: 'Fiber optic',
  OnlineSecurity: 'No',
  OnlineBackup: 'No',
  DeviceProtection: 'No',
  TechSupport: 'No',
  StreamingTV: 'Yes',
  StreamingMovies: 'No',
  Contract: 'Month-to-month',
  PaperlessBilling: 'Yes',
  PaymentMethod: 'Electronic check',
  MonthlyCharges: 79.85,
  TotalCharges: '479.10',
};

export function Predict() {
  const [activeTab, setActiveTab] = useState('single');

  // Single customer form state
  const [formData, setFormData] = useState(DEFAULT_CUSTOMER);
  const [fieldErrors, setFieldErrors] = useState({});
  const [singleResult, setSingleResult] = useState(null);
  const [loadingSingle, setLoadingSingle] = useState(false);
  const [globalError, setGlobalError] = useState(null);

  // Batch upload state
  const [selectedFile, setSelectedFile] = useState(null);
  const [batchResult, setBatchResult] = useState(null);
  const [loadingBatch, setLoadingBatch] = useState(false);
  const [batchError, setBatchError] = useState(null);

  const handleFieldChange = (field, val) => {
    setFormData((prev) => ({ ...prev, [field]: val }));
    // Clear error for that field
    if (fieldErrors[field]) {
      setFieldErrors((prev) => {
        const next = { ...prev };
        delete next[field];
        return next;
      });
    }
  };

  const runSinglePrediction = async () => {
    setLoadingSingle(true);
    setFieldErrors({});
    setGlobalError(null);
    setSingleResult(null);

    try {
      const payload = {
        ...formData,
        tenure: parseInt(formData.tenure, 10),
        SeniorCitizen: parseInt(formData.SeniorCitizen, 10),
        MonthlyCharges: parseFloat(formData.MonthlyCharges),
      };
      const res = await api.predictSingle(payload);
      setSingleResult(res);
    } catch (err) {
      if (err.status === 422 && err.data?.errors) {
        const errMap = {};
        err.data.errors.forEach((e) => {
          errMap[e.field] = e.message;
        });
        setFieldErrors(errMap);
      } else {
        setGlobalError(err.message || 'Prediction failed.');
      }
    } finally {
      setLoadingSingle(false);
    }
  };

  const handleSingleSubmit = async (e) => {
    e.preventDefault();
    await runSinglePrediction();
  };

  const handleBatchUpload = async () => {
    if (!selectedFile) return;
    setLoadingBatch(true);
    setBatchError(null);
    setBatchResult(null);

    try {
      const res = await api.predictBatch(selectedFile);
      setBatchResult(res);
    } catch (err) {
      setBatchError(err.message || 'Failed to process CSV file.');
    } finally {
      setLoadingBatch(false);
    }
  };

  const handleDownloadResultsCsv = () => {
    if (!batchResult || !batchResult.results.length) return;
    const header = 'customerID,churn_probability,risk_band\n';
    const rows = batchResult.results.map((r) =>
      `"${r.customer_id}","${r.churn_probability}","${r.risk_band}"`
    );
    const blob = new Blob([header + rows.join('\n')], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'batch_churn_predictions.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
      {/* Title */}
      <div>
        <h1 style={{ fontSize: '24px', marginBottom: '4px' }}>CHURN INFERENCE ENGINE</h1>
        <p className="label-mono">Single Customer Scoring & Bulk CSV Batch Prediction</p>
      </div>

      {/* Tabs */}
      <TabPills
        tabs={[
          { id: 'single', label: 'Single Customer' },
          { id: 'batch', label: 'Batch CSV Upload' },
        ]}
        activeTab={activeTab}
        onChange={setActiveTab}
      />

      {/* ============================================================= */}
      {/* TAB 1: SINGLE CUSTOMER PREDICTION                             */}
      {/* ============================================================= */}
      {activeTab === 'single' && (
        <div style={{ display: 'grid', gridTemplateColumns: '3fr 2fr', gap: 'var(--space-6)' }}>
          {/* Form */}
          <BorderedPanel title="CUSTOMER ATTRIBUTES INPUT">
            {globalError && (
              <div style={{ marginBottom: '16px' }}>
                <ErrorState error={globalError} retry={runSinglePrediction} />
              </div>
            )}

            <form onSubmit={handleSingleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
              
              {/* Account & Contract Tier */}
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 'var(--space-3)' }}>
                <div>
                  <label className="label-mono">Contract *</label>
                  <select
                    className="select-mono"
                    value={formData.Contract}
                    onChange={(e) => handleFieldChange('Contract', e.target.value)}
                  >
                    <option value="Month-to-month">Month-to-month</option>
                    <option value="One year">One year</option>
                    <option value="Two year">Two year</option>
                  </select>
                  {fieldErrors.Contract && <div className="field-error-box">{fieldErrors.Contract}</div>}
                </div>

                <div>
                  <label className="label-mono">Tenure (Months) *</label>
                  <input
                    type="number"
                    min="0"
                    max="72"
                    className="input-mono"
                    value={formData.tenure}
                    onChange={(e) => handleFieldChange('tenure', e.target.value)}
                  />
                  {fieldErrors.tenure && <div className="field-error-box">{fieldErrors.tenure}</div>}
                </div>
              </div>

              {/* Financial Charges */}
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 'var(--space-3)' }}>
                <div>
                  <label className="label-mono">Monthly Charges ($) *</label>
                  <input
                    type="number"
                    step="0.05"
                    min="0"
                    max="200"
                    className="input-mono"
                    value={formData.MonthlyCharges}
                    onChange={(e) => handleFieldChange('MonthlyCharges', e.target.value)}
                  />
                  {fieldErrors.MonthlyCharges && <div className="field-error-box">{fieldErrors.MonthlyCharges}</div>}
                </div>

                <div>
                  <label className="label-mono">Total Charges ($) *</label>
                  <input
                    type="text"
                    className="input-mono"
                    value={formData.TotalCharges}
                    placeholder="e.g. 479.10 or blank for tenure 0"
                    onChange={(e) => handleFieldChange('TotalCharges', e.target.value)}
                  />
                  {fieldErrors.TotalCharges && <div className="field-error-box">{fieldErrors.TotalCharges}</div>}
                </div>
              </div>

              {/* Internet & Payment */}
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 'var(--space-3)' }}>
                <div>
                  <label className="label-mono">Internet Service *</label>
                  <select
                    className="select-mono"
                    value={formData.InternetService}
                    onChange={(e) => handleFieldChange('InternetService', e.target.value)}
                  >
                    <option value="Fiber optic">Fiber optic</option>
                    <option value="DSL">DSL</option>
                    <option value="No">No</option>
                  </select>
                  {fieldErrors.InternetService && <div className="field-error-box">{fieldErrors.InternetService}</div>}
                </div>

                <div>
                  <label className="label-mono">Payment Method *</label>
                  <select
                    className="select-mono"
                    value={formData.PaymentMethod}
                    onChange={(e) => handleFieldChange('PaymentMethod', e.target.value)}
                  >
                    <option value="Electronic check">Electronic check</option>
                    <option value="Mailed check">Mailed check</option>
                    <option value="Bank transfer (automatic)">Bank transfer (automatic)</option>
                    <option value="Credit card (automatic)">Credit card (automatic)</option>
                  </select>
                  {fieldErrors.PaymentMethod && <div className="field-error-box">{fieldErrors.PaymentMethod}</div>}
                </div>
              </div>

              {/* Add-on Services Sub-Grid */}
              <div style={{ padding: '8px', background: 'var(--surface-alt)', border: '1px solid var(--ink)' }}>
                <div className="label-mono" style={{ marginBottom: '8px' }}>Security & Streaming Services</div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '8px' }}>
                  <div>
                    <label className="label-mono" style={{ fontSize: '10px' }}>Online Security</label>
                    <select className="select-mono" value={formData.OnlineSecurity} onChange={(e) => handleFieldChange('OnlineSecurity', e.target.value)}>
                      <option value="Yes">Yes</option>
                      <option value="No">No</option>
                      <option value="No internet service">No internet service</option>
                    </select>
                  </div>
                  <div>
                    <label className="label-mono" style={{ fontSize: '10px' }}>Tech Support</label>
                    <select className="select-mono" value={formData.TechSupport} onChange={(e) => handleFieldChange('TechSupport', e.target.value)}>
                      <option value="Yes">Yes</option>
                      <option value="No">No</option>
                      <option value="No internet service">No internet service</option>
                    </select>
                  </div>
                  <div>
                    <label className="label-mono" style={{ fontSize: '10px' }}>Online Backup</label>
                    <select className="select-mono" value={formData.OnlineBackup} onChange={(e) => handleFieldChange('OnlineBackup', e.target.value)}>
                      <option value="Yes">Yes</option>
                      <option value="No">No</option>
                      <option value="No internet service">No internet service</option>
                    </select>
                  </div>
                </div>
              </div>

              {/* Demographic Information */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 'var(--space-2)' }}>
                <div>
                  <label className="label-mono" style={{ fontSize: '10px' }}>Gender</label>
                  <select className="select-mono" value={formData.gender} onChange={(e) => handleFieldChange('gender', e.target.value)}>
                    <option value="Female">Female</option>
                    <option value="Male">Male</option>
                  </select>
                </div>
                <div>
                  <label className="label-mono" style={{ fontSize: '10px' }}>Senior Citizen</label>
                  <select className="select-mono" value={formData.SeniorCitizen} onChange={(e) => handleFieldChange('SeniorCitizen', e.target.value)}>
                    <option value={0}>No (0)</option>
                    <option value={1}>Yes (1)</option>
                  </select>
                </div>
                <div>
                  <label className="label-mono" style={{ fontSize: '10px' }}>Partner</label>
                  <select className="select-mono" value={formData.Partner} onChange={(e) => handleFieldChange('Partner', e.target.value)}>
                    <option value="Yes">Yes</option>
                    <option value="No">No</option>
                  </select>
                </div>
                <div>
                  <label className="label-mono" style={{ fontSize: '10px' }}>Paperless</label>
                  <select className="select-mono" value={formData.PaperlessBilling} onChange={(e) => handleFieldChange('PaperlessBilling', e.target.value)}>
                    <option value="Yes">Yes</option>
                    <option value="No">No</option>
                  </select>
                </div>
              </div>

              <div style={{ display: 'flex', gap: 'var(--space-3)', marginTop: '8px' }}>
                <OrangeButton type="submit" disabled={loadingSingle}>
                  <Sparkles size={16} />
                  <span>{loadingSingle ? 'Calculating Risk...' : 'Score Customer'}</span>
                </OrangeButton>
                <button
                  type="button"
                  className="btn"
                  onClick={() => { setFormData(DEFAULT_CUSTOMER); setFieldErrors({}); setSingleResult(null); }}
                >
                  Reset Defaults
                </button>
              </div>
            </form>
          </BorderedPanel>

          {/* Results Card */}
          <div>
            {singleResult ? (
              <BorderedPanel title="DIAGNOSTIC PREDICTION RESULT" alt={true}>
                {/* Risk score tile */}
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '16px' }}>
                  <div>
                    <div style={{ fontSize: '32px', fontWeight: '700', lineHeight: 1 }}>
                      {Math.round(singleResult.churn_probability * 100)}%
                    </div>
                    <div className="label-mono" style={{ marginTop: '4px' }}>CHURN PROBABILITY</div>
                  </div>
                  <RiskBadge band={singleResult.risk_band} />
                </div>

                {/* Top drivers */}
                <div style={{ marginBottom: '16px' }}>
                  <div className="label-mono" style={{ marginBottom: '6px' }}>PRIMARY RISK DRIVERS</div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
                    {singleResult.top_drivers.map((d, i) => (
                      <div
                        key={i}
                        style={{
                          background: 'var(--surface-card)',
                          padding: '6px 10px',
                          border: '1px solid var(--ink)',
                          fontSize: '12px',
                          fontWeight: '700',
                        }}
                      >
                        {d}
                      </div>
                    ))}
                  </div>
                </div>

                {/* Actionable recommendation */}
                <div>
                  <div className="label-mono" style={{ marginBottom: '6px' }}>RECOMMENDED ACTION</div>
                  <div
                    style={{
                      background: 'var(--accent-yellow)',
                      border: '2px solid var(--ink)',
                      padding: '12px',
                      fontSize: '12px',
                      fontWeight: '700',
                      lineHeight: 1.5,
                    }}
                  >
                    <Lightbulb size={18} style={{ display: 'inline', verticalAlign: 'text-bottom', marginRight: '6px' }} />
                    {singleResult.recommended_action}
                  </div>
                </div>
              </BorderedPanel>
            ) : (
              <div
                className="panel-bordered-alt"
                style={{
                  height: '100%',
                  display: 'flex',
                  flexDirection: 'column',
                  justifyContent: 'center',
                  alignItems: 'center',
                  padding: 'var(--space-8)',
                  textAlign: 'center',
                }}
              >
                <Sparkles size={36} color="var(--ink-muted)" style={{ marginBottom: '12px' }} />
                <h4 style={{ marginBottom: '6px' }}>Ready for Inference</h4>
                <p style={{ fontSize: '12px', color: 'var(--ink-muted)', maxWidth: '280px' }}>
                  Fill in customer attributes on the left and submit to view instant risk scoring, key drivers, and recommended retention tactics.
                </p>
              </div>
            )}
          </div>

          {/* What-If Panel for single-customer form */}
          <div style={{ gridColumn: '1 / -1' }}>
            <WhatIfPanel baseAttributes={formData} />
          </div>
        </div>
      )}

      {/* ============================================================= */}
      {/* TAB 2: BATCH CSV PREDICTION                                   */}
      {/* ============================================================= */}
      {activeTab === 'batch' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
          <div style={{ display: 'grid', gridTemplateColumns: '2fr 1fr', gap: 'var(--space-4)' }}>
            
            {/* Dropzone */}
            <BorderedPanel title="BULK CSV INGESTION">
              <FileDropzone onFileSelected={setSelectedFile} loading={loadingBatch} />
              
              {selectedFile && (
                <div style={{ marginTop: '12px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <div style={{ fontSize: '12px', fontWeight: '700' }}>
                    <FileText size={16} style={{ verticalAlign: 'text-bottom', marginRight: '4px' }} />
                    {selectedFile.name} ({(selectedFile.size / 1024).toFixed(1)} KB)
                  </div>
                  <OrangeButton size="sm" onClick={handleBatchUpload} disabled={loadingBatch}>
                    {loadingBatch ? 'Scoring...' : 'Upload & Score Batch'}
                  </OrangeButton>
                </div>
              )}
            </BorderedPanel>

            {/* Template Download Panel */}
            <BorderedPanel title="CSV SPECIFICATION & TEMPLATE" alt={true}>
              <p style={{ fontSize: '12px', marginBottom: '14px', lineHeight: 1.5 }}>
                Your upload CSV must include standard Telco columns. Header names are validated automatically.
              </p>
              <a
                href={api.getBatchTemplateUrl()}
                download="customer_churn_batch_template.csv"
                className="btn btn-sm btn-yellow"
                style={{ width: '100%', justifyContent: 'center' }}
              >
                <Download size={14} />
                <span>Download CSV Template</span>
              </a>
            </BorderedPanel>
          </div>

          {/* Batch Error State */}
          {batchError && <ErrorState error={batchError} retry={handleBatchUpload} />}

          {/* Batch Results Output */}
          {batchResult && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
              {/* Batch Summary Telemetry */}
              <div
                className="panel-bordered-alt"
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  padding: '12px var(--space-4)',
                }}
              >
                <div>
                  <span style={{ fontWeight: '700', fontSize: '14px' }}>
                    Batch Completed: {batchResult.results.length} Scored Successfully
                  </span>
                  {batchResult.errors.length > 0 && (
                    <span style={{ color: 'var(--accent-orange-dark)', marginLeft: '12px', fontWeight: '700' }}>
                      ({batchResult.errors.length} Malformed Rows Isolated)
                    </span>
                  )}
                </div>
                <OrangeButton size="sm" onClick={handleDownloadResultsCsv}>
                  <Download size={14} /> Download Scored CSV
                </OrangeButton>
              </div>

              {/* Data Quality & PSI Drift Panel */}
              {batchResult.data_quality && (() => {
                const dq = batchResult.data_quality;
                const statusBadgeStyle =
                  dq.status === 'alert'
                    ? { background: 'var(--accent-orange)', color: 'var(--ink)' }
                    : dq.status === 'warning'
                    ? { background: 'var(--accent-yellow)', color: 'var(--ink)' }
                    : { background: 'var(--surface-card)', color: 'var(--ink)' };

                const hasIssues =
                  dq.missing_columns.length > 0 ||
                  Object.keys(dq.null_counts).length > 0 ||
                  Object.keys(dq.out_of_range_counts).length > 0 ||
                  Object.keys(dq.unseen_categories).length > 0;

                return (
                  <BorderedPanel
                    title="DATA QUALITY & DRIFT REPORT"
                    subtitle={`Uploaded rows: ${dq.rows.toLocaleString()} — ${dq.note}`}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px', flexWrap: 'wrap', gap: '8px' }}>
                      <div style={{ fontSize: '11px', color: 'var(--ink-muted)' }}>
                        PSI (Population Stability Index) measures how much each upload feature&apos;s distribution shifted from training data (&lt; 0.10 stable, 0.10–0.25 moderate, &gt; 0.25 significant).
                      </div>
                      <span className="badge" style={statusBadgeStyle}>
                        STATUS: {dq.status.toUpperCase()}
                      </span>
                    </div>

                    {/* Plain-language issues summary */}
                    {hasIssues ? (
                      <div
                        style={{
                          background: '#FFF1EA',
                          border: '2px solid var(--accent-orange)',
                          padding: '10px 12px',
                          marginBottom: '12px',
                          fontSize: '12px',
                          display: 'flex',
                          flexDirection: 'column',
                          gap: '4px',
                        }}
                      >
                        {dq.missing_columns.length > 0 && (
                          <div>
                            <strong>Missing required columns:</strong> {dq.missing_columns.join(', ')}
                          </div>
                        )}
                        {Object.keys(dq.null_counts).length > 0 && (
                          <div>
                            <strong>Null / missing values found:</strong>{' '}
                            {Object.entries(dq.null_counts)
                              .map(([col, cnt]) => `${col} (${cnt})`)
                              .join(', ')}
                          </div>
                        )}
                        {Object.keys(dq.out_of_range_counts).length > 0 && (
                          <div>
                            <strong>Out-of-range or unparseable numbers:</strong>{' '}
                            {Object.entries(dq.out_of_range_counts)
                              .map(([col, cnt]) => `${col} (${cnt})`)
                              .join(', ')}
                          </div>
                        )}
                        {Object.keys(dq.unseen_categories).length > 0 && (
                          <div>
                            <strong>Unseen category values:</strong>{' '}
                            {Object.entries(dq.unseen_categories)
                              .map(([col, vals]) => `${col}: [${vals.join(', ')}]`)
                              .join('; ')}
                          </div>
                        )}
                      </div>
                    ) : (
                      <div
                        style={{
                          background: 'var(--surface-card)',
                          border: '1.5px solid var(--ink)',
                          padding: '8px 12px',
                          marginBottom: '12px',
                          fontSize: '12px',
                        }}
                      >
                        No missing columns, null values, out-of-range numbers, or unseen categories detected.
                      </div>
                    )}

                    {/* Drift table */}
                    {dq.drift && dq.drift.length > 0 && (
                      <div className="table-container" style={{ maxHeight: '260px', overflowY: 'auto' }}>
                        <table className="neo-table">
                          <thead>
                            <tr>
                              <th>Feature</th>
                              <th>Type</th>
                              <th>PSI</th>
                              <th>Status</th>
                            </tr>
                          </thead>
                          <tbody>
                            {dq.drift.map((d) => {
                              const rowBg =
                                d.status === 'significant'
                                  ? '#FFF1EA'
                                  : d.status === 'moderate'
                                  ? '#FFF9DB'
                                  : 'transparent';
                              const badgeBg =
                                d.status === 'significant'
                                  ? 'var(--accent-orange)'
                                  : d.status === 'moderate'
                                  ? 'var(--accent-yellow)'
                                  : 'var(--surface)';

                              return (
                                <tr key={d.feature} style={{ background: rowBg }}>
                                  <td><strong>{d.feature}</strong></td>
                                  <td><span className="label-mono">{d.type}</span></td>
                                  <td>{d.psi.toFixed(4)}</td>
                                  <td>
                                    <span className="badge" style={{ background: badgeBg, fontSize: '10px', padding: '1px 6px' }}>
                                      {d.status.toUpperCase()}
                                    </span>
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </BorderedPanel>
                );
              })()}

              {/* Per-row errors callout if any */}
              {batchResult.errors.length > 0 && (
                <div style={{ background: '#FFF1EA', border: '2px solid var(--accent-orange)', padding: '12px' }}>
                  <div className="label-mono" style={{ color: 'var(--accent-orange-dark)', marginBottom: '6px' }}>
                    BATCH ROW-LEVEL PARSING ERRORS
                  </div>
                  <div style={{ maxHeight: '120px', overflowY: 'auto', fontSize: '11px' }}>
                    {batchResult.errors.map((err, i) => (
                      <div key={i} style={{ padding: '2px 0' }}>
                        <strong>Row {err.row}:</strong> {err.message}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Results Table */}
              <BorderedPanel title="BATCH SCORING OUTPUT" subtitle="Customer risk probabilities and bands">
                <DataTable
                  columns={[
                    { header: 'Customer ID', accessor: 'customer_id' },
                    {
                      header: 'Risk Band',
                      render: (r) => <RiskBadge band={r.risk_band} />,
                    },
                    {
                      header: 'Churn Probability',
                      render: (r) => `${(r.churn_probability * 100).toFixed(1)}%`,
                    },
                  ]}
                  data={batchResult.results}
                  keyField="customer_id"
                />
              </BorderedPanel>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
