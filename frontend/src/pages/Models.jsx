import React, { useEffect, useState } from 'react';
import {
  Sliders,
  DollarSign,
  AlertOctagon,
  TrendingUp,
  Cpu,
  Layers,
  Info,
} from 'lucide-react';
import {
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  ReferenceLine,
} from 'recharts';
import { api } from '../api/client';
import { BorderedPanel, OrangeButton } from '../components/BaseComponents';
import { Skeleton, ErrorState } from '../components/UIUtilities';

export function Models() {
  const [modelsData, setModelsData] = useState(null);
  const [selectedModel, setSelectedModel] = useState('');
  const [curvesData, setCurvesData] = useState(null);
  const [importanceData, setImportanceData] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  // Live threshold simulation state
  const [thresholdVal, setThresholdVal] = useState(0.25);
  const [thresholdSim, setThresholdSim] = useState(null);
  const [loadingSim, setLoadingSim] = useState(false);

  const fetchInitialData = async () => {
    try {
      setLoading(true);
      setError(null);
      const [mRes, fRes] = await Promise.all([
        api.getModels(),
        api.getFeatureImportance(),
      ]);
      setModelsData(mRes);
      setSelectedModel(mRes.active_model);
      setThresholdVal(mRes.threshold);
      setImportanceData(fRes);

      // Fetch curves for active model
      const cRes = await api.getModelCurves(mRes.active_model);
      setCurvesData(cRes);

      // Initial threshold simulation
      const tRes = await api.simulateThreshold(mRes.threshold);
      setThresholdSim(tRes);
    } catch (err) {
      setError(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchInitialData();
  }, []);

  const handleSelectModel = async (name) => {
    setSelectedModel(name);
    try {
      const cRes = await api.getModelCurves(name);
      setCurvesData(cRes);
    } catch (err) {
      console.error('Failed to load curves for model:', err);
    }
  };

  const handleThresholdChange = async (val) => {
    setThresholdVal(val);
    setLoadingSim(true);
    try {
      const tRes = await api.simulateThreshold(val);
      setThresholdSim(tRes);
    } catch (err) {
      console.error('Threshold simulation failed:', err);
    } finally {
      setLoadingSim(false);
    }
  };

  if (loading) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
        <Skeleton height="260px" />
        <Skeleton height="320px" />
      </div>
    );
  }

  if (error) {
    return <ErrorState error={error} retry={fetchInitialData} />;
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
      {/* Title */}
      <div>
        <h1 style={{ fontSize: '24px', marginBottom: '4px' }}>MODEL BENCHMARKS & ECONOMICS</h1>
        <p className="label-mono">Algorithm Comparison, Evaluation Curves & Cost Threshold Tuning</p>
      </div>

      {/* 1. Comparison Table */}
      <BorderedPanel
        title="CANDIDATE MODEL COMPARISON"
        subtitle="Evaluated across 5-Fold Stratified Cross-Validation and Independent Test Set"
      >
        <div className="table-container">
          <table className="neo-table">
            <thead>
              <tr>
                <th>Model Architecture</th>
                <th>Imbalance Handling</th>
                <th>Test ROC-AUC</th>
                <th>Test PR-AUC</th>
                <th>Test Precision</th>
                <th>Test Recall</th>
                <th>Test F1</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {modelsData.models.map((m) => {
                const isChampion = m.name === modelsData.active_model;
                return (
                  <tr
                    key={m.name}
                    style={{
                      background: isChampion ? '#FFE8D9' : 'transparent',
                      fontWeight: isChampion ? '700' : 'normal',
                    }}
                  >
                    <td>
                      <button
                        className="btn btn-sm"
                        style={{
                          background: selectedModel === m.name ? 'var(--accent-orange)' : 'var(--surface)',
                          boxShadow: 'none',
                          padding: '2px 8px',
                        }}
                        onClick={() => handleSelectModel(m.name)}
                      >
                        {m.name}
                      </button>
                    </td>
                    <td><span className="label-mono">{m.imbalance_handling}</span></td>
                    <td>{m.roc_auc.toFixed(4)}</td>
                    <td><strong>{m.pr_auc.toFixed(4)}</strong></td>
                    <td>{m.precision.toFixed(4)}</td>
                    <td>{m.recall.toFixed(4)}</td>
                    <td>{m.f1.toFixed(4)}</td>
                    <td>
                      {isChampion ? (
                        <span className="badge badge-high">CHAMPION</span>
                      ) : m.name === 'dummy' ? (
                        <span className="badge badge-low">BASELINE</span>
                      ) : (
                        <span className="badge badge-low">CANDIDATE</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div style={{ marginTop: '10px', fontSize: '11px', color: 'var(--ink-muted)' }}>
          * Champion selected by PR-AUC on Cross-Validation. Click any model to inspect its curves below.
        </div>
      </BorderedPanel>

      {/* 2. Curves & Confusion Matrix */}
      {curvesData && (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 'var(--space-4)' }}>
          
          {/* ROC Curve */}
          <BorderedPanel title={`ROC CURVE (${selectedModel})`}>
            <div style={{ height: '200px', width: '100%' }}>
              <ResponsiveContainer>
                <LineChart data={curvesData.roc} margin={{ top: 10, right: 10, left: -20, bottom: 10 }}>
                  <CartesianGrid strokeDasharray="2 2" stroke="var(--surface-alt)" />
                  <XAxis dataKey="fpr" tick={{ fontFamily: 'var(--font-mono)', fontSize: 10 }} stroke="var(--ink)" />
                  <YAxis tick={{ fontFamily: 'var(--font-mono)', fontSize: 10 }} stroke="var(--ink)" />
                  <Tooltip contentStyle={{ background: 'var(--surface-card)', border: '2px solid var(--ink)', fontFamily: 'var(--font-mono)', fontSize: 11 }} />
                  <Line type="monotone" dataKey="tpr" stroke="var(--accent-orange)" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div className="label-mono" style={{ textAlign: 'center', marginTop: '6px' }}>False Positive Rate vs True Positive Rate</div>
          </BorderedPanel>

          {/* PR Curve */}
          <BorderedPanel title={`PR CURVE (${selectedModel})`}>
            <div style={{ height: '200px', width: '100%' }}>
              <ResponsiveContainer>
                <LineChart data={curvesData.pr} margin={{ top: 10, right: 10, left: -20, bottom: 10 }}>
                  <CartesianGrid strokeDasharray="2 2" stroke="var(--surface-alt)" />
                  <XAxis dataKey="recall" tick={{ fontFamily: 'var(--font-mono)', fontSize: 10 }} stroke="var(--ink)" />
                  <YAxis tick={{ fontFamily: 'var(--font-mono)', fontSize: 10 }} stroke="var(--ink)" />
                  <Tooltip contentStyle={{ background: 'var(--surface-card)', border: '2px solid var(--ink)', fontFamily: 'var(--font-mono)', fontSize: 11 }} />
                  <Line type="monotone" dataKey="precision" stroke="var(--ink)" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div className="label-mono" style={{ textAlign: 'center', marginTop: '6px' }}>Recall vs Precision Curve</div>
          </BorderedPanel>

          {/* Confusion Matrix */}
          <BorderedPanel title="CONFUSION MATRIX (TEST SET)">
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px', marginTop: '12px', textAlign: 'center' }}>
              <div style={{ background: 'var(--surface-card)', border: '1.5px solid var(--ink)', padding: '12px' }}>
                <div style={{ fontSize: '20px', fontWeight: '700' }}>{curvesData.confusion_matrix[0][0]}</div>
                <div className="label-mono" style={{ fontSize: '10px' }}>TRUE NEGATIVES</div>
              </div>
              <div style={{ background: '#FFF1EA', border: '1.5px solid var(--accent-orange)', padding: '12px' }}>
                <div style={{ fontSize: '20px', fontWeight: '700', color: 'var(--accent-orange-dark)' }}>{curvesData.confusion_matrix[0][1]}</div>
                <div className="label-mono" style={{ fontSize: '10px' }}>FALSE ALARMS (FP)</div>
              </div>
              <div style={{ background: '#FFF1EA', border: '1.5px solid var(--accent-orange)', padding: '12px' }}>
                <div style={{ fontSize: '20px', fontWeight: '700', color: 'var(--accent-orange-dark)' }}>{curvesData.confusion_matrix[1][0]}</div>
                <div className="label-mono" style={{ fontSize: '10px' }}>MISSED CHURN (FN)</div>
              </div>
              <div style={{ background: 'var(--surface-card)', border: '1.5px solid var(--ink)', padding: '12px' }}>
                <div style={{ fontSize: '20px', fontWeight: '700' }}>{curvesData.confusion_matrix[1][1]}</div>
                <div className="label-mono" style={{ fontSize: '10px' }}>TRUE POSITIVES</div>
              </div>
            </div>
            <div className="label-mono" style={{ textAlign: 'center', marginTop: '16px', fontSize: '10px' }}>
              Evaluated at default threshold (0.50)
            </div>
          </BorderedPanel>
        </div>
      )}

      {/* 3. Live Threshold Simulator */}
      <BorderedPanel
        title="LIVE ECONOMIC THRESHOLD SIMULATOR"
        subtitle="Simulate expected financial cost by adjusting decision cutoff"
        alt={true}
      >
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 2fr', gap: 'var(--space-6)', alignItems: 'center' }}>
          {/* Slider input */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span className="label-mono">Decision Threshold:</span>
              <span style={{ fontSize: '20px', fontWeight: '700' }}>{thresholdVal.toFixed(3)}</span>
            </div>
            <input
              type="range"
              min="0.05"
              max="0.95"
              step="0.01"
              value={thresholdVal}
              onChange={(e) => handleThresholdChange(parseFloat(e.target.value))}
              style={{ width: '100%', accentColor: 'var(--accent-orange)', cursor: 'pointer' }}
            />
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '10px', color: 'var(--ink-muted)' }}>
              <span>0.05 (High Recall)</span>
              <span>Optimal: {modelsData.threshold.toFixed(3)}</span>
              <span>0.95 (High Precision)</span>
            </div>
          </div>

          {/* Real-time simulation metrics */}
          {thresholdSim && (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 'var(--space-3)' }}>
              <div className="panel-bordered" style={{ padding: '8px 12px' }}>
                <div className="label-mono" style={{ fontSize: '10px' }}>EXPECTED COST</div>
                <div style={{ fontSize: '18px', fontWeight: '700', color: 'var(--accent-orange-dark)' }}>
                  ${thresholdSim.expected_cost.toLocaleString()}
                </div>
              </div>
              <div className="panel-bordered" style={{ padding: '8px 12px' }}>
                <div className="label-mono" style={{ fontSize: '10px' }}>FLAGGED ACCOUNTS</div>
                <div style={{ fontSize: '18px', fontWeight: '700' }}>
                  {thresholdSim.flagged_count}
                </div>
              </div>
              <div className="panel-bordered" style={{ padding: '8px 12px' }}>
                <div className="label-mono" style={{ fontSize: '10px' }}>RECALL RATE</div>
                <div style={{ fontSize: '18px', fontWeight: '700' }}>
                  {(thresholdSim.recall * 100).toFixed(1)}%
                </div>
              </div>
              <div className="panel-bordered" style={{ padding: '8px 12px' }}>
                <div className="label-mono" style={{ fontSize: '10px' }}>PRECISION</div>
                <div style={{ fontSize: '18px', fontWeight: '700' }}>
                  {(thresholdSim.precision * 100).toFixed(1)}%
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Plain language cost explanation */}
        <div style={{ marginTop: '16px', padding: '12px', background: 'var(--surface-card)', border: '1.5px solid var(--ink)', fontSize: '12px', lineHeight: 1.5 }}>
          <strong>Business Economics Takeaway:</strong> A missed churner costs <strong>$300</strong> in lost lifetime value, whereas a false alarm retention discount costs only <strong>$50</strong>. Because false negatives are 6x more penalized, tuning the threshold down to ~<strong>{modelsData.threshold}</strong> minimizes net business cost and captures over 93% of at-risk accounts.
        </div>
      </BorderedPanel>

      {/* 4. Global Feature Importance */}
      <BorderedPanel
        title="GLOBAL TEST PERMUTATION IMPORTANCE"
        subtitle="Decrease in test-set PR-AUC when feature values are randomly shuffled"
      >
        <div style={{ height: '300px', width: '100%' }}>
          <ResponsiveContainer>
            <BarChart
              data={importanceData.slice(0, 10)}
              layout="vertical"
              margin={{ top: 10, right: 30, left: 80, bottom: 10 }}
            >
              <CartesianGrid strokeDasharray="2 2" stroke="var(--surface-alt)" />
              <XAxis type="number" stroke="var(--ink)" tick={{ fontFamily: 'var(--font-mono)', fontSize: 10 }} />
              <YAxis type="category" dataKey="feature" stroke="var(--ink)" tick={{ fontFamily: 'var(--font-mono)', fontSize: 11 }} />
              <Tooltip contentStyle={{ background: 'var(--surface-card)', border: '2px solid var(--ink)', fontFamily: 'var(--font-mono)', fontSize: 12 }} />
              <Bar dataKey="importance" fill="var(--accent-orange)" stroke="var(--ink)" strokeWidth={1.5} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </BorderedPanel>

      {/* 5. Limitations Panel */}
      <div
        className="panel-bordered"
        style={{
          background: 'var(--surface-card)',
          border: '2px solid var(--ink)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '8px' }}>
          <AlertOctagon size={20} color="var(--accent-orange-dark)" />
          <h3 style={{ fontSize: '15px', textTransform: 'uppercase' }}>SYSTEM ASSUMPTIONS & DATA LIMITATIONS</h3>
        </div>
        <ul style={{ paddingLeft: '20px', fontSize: '12px', display: 'flex', flexDirection: 'column', gap: '6px', color: 'var(--ink)' }}>
          <li>
            <strong>Single-Company Dataset:</strong> Model parameters reflect customer churn dynamics from a single IBM Telco cohort (7,043 observations) and may not generalize to different subscription models.
          </li>
          <li>
            <strong>Cross-Sectional Nature:</strong> The dataset is an observational cross-sectional snapshot with no temporal event timestamps or billing sequence history.
          </li>
          <li>
            <strong>Cost Matrix Asymmetry:</strong> Optimization relies on static economics ($300 missed churner vs $50 false alarm). Changing marketing retention incentives will shift the optimal threshold.
          </li>
          {modelsData.data_source === 'synthetic' && (
            <li style={{ color: 'var(--accent-orange-dark)', fontWeight: '700' }}>
              <strong>Synthetic Demo Warning:</strong> Currently running on fallback synthetic data.
            </li>
          )}
        </ul>
      </div>
    </div>
  );
}
