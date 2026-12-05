import React, { useEffect, useState } from 'react';
import {
  Users,
  DollarSign,
  TrendingUp,
  Percent,
  ShieldCheck,
  Download,
  Calculator,
  AlertOctagon,
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Cell,
  ReferenceLine,
} from 'recharts';
import { api } from '../api/client';
import { KpiCard, BorderedPanel, OrangeButton } from '../components/BaseComponents';
import { Skeleton, ErrorState, DataTable } from '../components/UIUtilities';

const DEFAULT_INPUTS = {
  budget: 5000,
  offer_cost: 50,
  offer_success_rate: 0.35,
  retained_months: 12,
};

export function Planner() {
  const [inputs, setInputs] = useState(DEFAULT_INPUTS);
  const [fieldErrors, setFieldErrors] = useState({});
  const [plan, setPlan] = useState(null);
  const [loading, setLoading] = useState(true);
  const [exporting, setExporting] = useState(false);
  const [error, setError] = useState(null);

  const runPlan = async (params = inputs) => {
    setLoading(true);
    setError(null);
    setFieldErrors({});
    try {
      const payload = {
        budget: Number(params.budget),
        offer_cost: Number(params.offer_cost),
        offer_success_rate: Number(params.offer_success_rate),
        retained_months: parseInt(params.retained_months, 10),
      };
      const res = await api.runPlanner(payload);
      setPlan(res);
    } catch (err) {
      if (err.status === 422 && err.data?.errors) {
        const errMap = {};
        err.data.errors.forEach((e) => {
          errMap[e.field] = e.message;
        });
        setFieldErrors(errMap);
      } else {
        setError(err);
      }
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    runPlan(DEFAULT_INPUTS);
  }, []);

  const handleChange = (field, value) => {
    setInputs((prev) => ({ ...prev, [field]: value }));
    if (fieldErrors[field]) {
      setFieldErrors((prev) => {
        const next = { ...prev };
        delete next[field];
        return next;
      });
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    runPlan(inputs);
  };

  const handleExportCsv = async () => {
    setExporting(true);
    setError(null);
    try {
      const payload = {
        budget: Number(inputs.budget),
        offer_cost: Number(inputs.offer_cost),
        offer_success_rate: Number(inputs.offer_success_rate),
        retained_months: parseInt(inputs.retained_months, 10),
      };
      const csvText = await api.exportPlannerCsv(payload);
      const blob = new Blob([csvText], { type: 'text/csv' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'retention_plan_customers.csv';
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err);
    } finally {
      setExporting(false);
    }
  };

  const comparisonData = plan
    ? [
        {
          strategy: 'Model Targeting',
          roiPct: Number((plan.roi * 100).toFixed(1)),
          netGain: plan.expected_net_gain,
          fill: 'var(--accent-orange)',
        },
        {
          strategy: 'Random (Same Count)',
          roiPct: Number((plan.vs_random.roi_random * 100).toFixed(1)),
          netGain: plan.vs_random.expected_net_gain_random_same_count,
          fill: 'var(--surface-alt)',
        },
        {
          strategy: 'Held-Out Backtest',
          roiPct: Number((plan.backtest.roi * 100).toFixed(1)),
          netGain: plan.backtest.net_gain,
          fill: 'var(--accent-yellow)',
        },
      ]
    : [];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
      {/* Header */}
      <div>
        <h1 style={{ fontSize: '24px', marginBottom: '4px' }}>RETENTION ROI PLANNER</h1>
        <p className="label-mono">
          Budget-Constrained Expected Value Ranking & Held-Out Test Backtest
        </p>
      </div>

      {/* Assumptions Input Panel */}
      <BorderedPanel
        title="CAMPAIGN ASSUMPTIONS & BUDGET"
        subtitle="Adjust financial assumptions and compute optimal customer targeting"
        alt={true}
      >
        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 'var(--space-4)' }}>
            {/* Budget */}
            <div className="panel-bordered" style={{ padding: '12px' }}>
              <label className="label-mono">Total Budget ($)</label>
              <input
                type="number"
                min="0"
                step="50"
                className="input-mono"
                value={inputs.budget}
                onChange={(e) => handleChange('budget', e.target.value)}
                style={{ marginTop: '6px' }}
              />
              <input
                type="range"
                min="0"
                max="50000"
                step="250"
                value={Math.min(50000, Math.max(0, Number(inputs.budget) || 0))}
                onChange={(e) => handleChange('budget', e.target.value)}
                style={{ width: '100%', accentColor: 'var(--accent-orange)', marginTop: '8px', cursor: 'pointer' }}
              />
              {fieldErrors.budget && <div className="field-error-box">{fieldErrors.budget}</div>}
            </div>

            {/* Offer Cost */}
            <div className="panel-bordered" style={{ padding: '12px' }}>
              <label className="label-mono">Offer Cost / Customer ($)</label>
              <input
                type="number"
                min="1"
                step="5"
                className="input-mono"
                value={inputs.offer_cost}
                onChange={(e) => handleChange('offer_cost', e.target.value)}
                style={{ marginTop: '6px' }}
              />
              <input
                type="range"
                min="5"
                max="500"
                step="5"
                value={Math.min(500, Math.max(5, Number(inputs.offer_cost) || 5))}
                onChange={(e) => handleChange('offer_cost', e.target.value)}
                style={{ width: '100%', accentColor: 'var(--accent-orange)', marginTop: '8px', cursor: 'pointer' }}
              />
              {fieldErrors.offer_cost && <div className="field-error-box">{fieldErrors.offer_cost}</div>}
            </div>

            {/* Offer Success Rate */}
            <div className="panel-bordered" style={{ padding: '12px' }}>
              <label className="label-mono">Offer Success Rate (0–1)</label>
              <input
                type="number"
                min="0"
                max="1"
                step="0.01"
                className="input-mono"
                value={inputs.offer_success_rate}
                onChange={(e) => handleChange('offer_success_rate', e.target.value)}
                style={{ marginTop: '6px' }}
              />
              <input
                type="range"
                min="0"
                max="1"
                step="0.01"
                value={Math.min(1, Math.max(0, Number(inputs.offer_success_rate) || 0))}
                onChange={(e) => handleChange('offer_success_rate', e.target.value)}
                style={{ width: '100%', accentColor: 'var(--accent-orange)', marginTop: '8px', cursor: 'pointer' }}
              />
              {fieldErrors.offer_success_rate && <div className="field-error-box">{fieldErrors.offer_success_rate}</div>}
            </div>

            {/* Retained Months */}
            <div className="panel-bordered" style={{ padding: '12px' }}>
              <label className="label-mono">Retained Months (1–60)</label>
              <input
                type="number"
                min="1"
                max="60"
                step="1"
                className="input-mono"
                value={inputs.retained_months}
                onChange={(e) => handleChange('retained_months', e.target.value)}
                style={{ marginTop: '6px' }}
              />
              <input
                type="range"
                min="1"
                max="60"
                step="1"
                value={Math.min(60, Math.max(1, parseInt(inputs.retained_months, 10) || 1))}
                onChange={(e) => handleChange('retained_months', e.target.value)}
                style={{ width: '100%', accentColor: 'var(--accent-orange)', marginTop: '8px', cursor: 'pointer' }}
              />
              {fieldErrors.retained_months && <div className="field-error-box">{fieldErrors.retained_months}</div>}
            </div>
          </div>

          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
            <div style={{ fontSize: '11px', color: 'var(--ink-muted)' }}>
              Expected Net Value<sub>i</sub> = (p<sub>churn,i</sub> × success_rate × MonthlyCharges<sub>i</sub> × retained_months) − offer_cost
            </div>
            <div style={{ display: 'flex', gap: '10px' }}>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  setInputs(DEFAULT_INPUTS);
                  runPlan(DEFAULT_INPUTS);
                }}
              >
                Reset Defaults
              </button>
              <OrangeButton type="submit" disabled={loading}>
                <Calculator size={16} />
                <span>{loading ? 'Calculating...' : 'Calculate Plan'}</span>
              </OrangeButton>
            </div>
          </div>
        </form>
      </BorderedPanel>

      {/* Error State */}
      {error && <ErrorState error={error} retry={() => runPlan(inputs)} />}

      {/* Loading State */}
      {loading && !error && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
          <Skeleton height="110px" />
          <Skeleton height="280px" />
        </div>
      )}

      {/* Results */}
      {!loading && !error && plan && (
        <>
          {/* KPI Cards */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))', gap: 'var(--space-4)' }}>
            <KpiCard
              title="CUSTOMERS CONTACTED"
              value={plan.contacted.toLocaleString()}
              subtitle={`Within $${Number(inputs.budget).toLocaleString()} budget`}
              icon={Users}
            />
            <KpiCard
              title="TOTAL SPEND"
              value={`$${plan.spend.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`}
              subtitle={`$${Number(inputs.offer_cost).toFixed(2)} per offer`}
              icon={DollarSign}
            />
            <KpiCard
              title="EXPECTED SAVED"
              value={plan.expected_customers_saved.toFixed(1)}
              subtitle="Expected retained accounts"
              icon={ShieldCheck}
            />
            <KpiCard
              title="EXPECTED NET GAIN"
              value={`$${plan.expected_net_gain.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`}
              subtitle={`Rev saved: $${plan.expected_revenue_saved.toLocaleString()}`}
              icon={TrendingUp}
              alert={plan.expected_net_gain <= 0}
            />
            <KpiCard
              title="PROJECTED ROI"
              value={`${(plan.roi * 100).toFixed(1)}%`}
              subtitle="Net gain / total spend"
              icon={Percent}
            />
          </div>

          {/* Model vs Random vs Backtest Comparison */}
          <BorderedPanel
            title="TARGETING ROI COMPARISON: MODEL VS RANDOM VS HELD-OUT BACKTEST"
            subtitle="Backtest applies the exact same contact fraction to unseen test customers using true churn labels"
          >
            <div style={{ height: '260px', width: '100%' }}>
              <ResponsiveContainer>
                <BarChart data={comparisonData} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                  <CartesianGrid strokeDasharray="2 2" stroke="var(--surface-alt)" vertical={false} />
                  <XAxis dataKey="strategy" tick={{ fontFamily: 'var(--font-mono)', fontSize: 11, fill: 'var(--ink)' }} stroke="var(--ink)" />
                  <YAxis tickFormatter={(v) => `${v}%`} tick={{ fontFamily: 'var(--font-mono)', fontSize: 11, fill: 'var(--ink)' }} stroke="var(--ink)" />
                  <Tooltip
                    formatter={(val) => [`${val}%`, 'ROI']}
                    contentStyle={{ background: 'var(--surface-card)', border: '2px solid var(--ink)', fontFamily: 'var(--font-mono)', fontSize: 12 }}
                  />
                  <ReferenceLine y={0} stroke="var(--ink)" strokeWidth={1.5} />
                  <Bar dataKey="roiPct" stroke="var(--ink)" strokeWidth={1.5}>
                    {comparisonData.map((entry, idx) => (
                      <Cell key={idx} fill={entry.fill} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 'var(--space-3)', marginTop: '12px' }}>
              <div className="panel-bordered" style={{ padding: '10px', background: 'var(--surface-card)' }}>
                <div className="label-mono" style={{ fontSize: '10px' }}>MODEL TARGETING (FULL COHORT)</div>
                <div style={{ fontWeight: '700', fontSize: '14px' }}>
                  Net Gain: ${plan.expected_net_gain.toLocaleString()} ({plan.contacted} contacted)
                </div>
              </div>
              <div className="panel-bordered" style={{ padding: '10px', background: 'var(--surface-card)' }}>
                <div className="label-mono" style={{ fontSize: '10px' }}>RANDOM OUTREACH (SAME COUNT)</div>
                <div style={{ fontWeight: '700', fontSize: '14px' }}>
                  Net Gain: ${plan.vs_random.expected_net_gain_random_same_count.toLocaleString()} ({plan.contacted} contacted)
                </div>
              </div>
              <div className="panel-bordered" style={{ padding: '10px', background: 'var(--surface-card)' }}>
                <div className="label-mono" style={{ fontSize: '10px' }}>HELD-OUT BACKTEST (TRUE OUTCOMES)</div>
                <div style={{ fontWeight: '700', fontSize: '14px' }}>
                  Net Gain: ${plan.backtest.net_gain.toLocaleString()} ({plan.backtest.actual_churners_reached}/{plan.backtest.contacted} actual churners)
                </div>
              </div>
            </div>
          </BorderedPanel>

          {/* Visible Caveat */}
          <div
            className="panel-bordered"
            style={{
              background: '#FFF1EA',
              border: '2px solid var(--accent-orange)',
              display: 'flex',
              alignItems: 'flex-start',
              gap: '10px',
              padding: '12px 16px',
              fontSize: '12px',
              lineHeight: 1.5,
            }}
          >
            <AlertOctagon size={18} color="var(--accent-orange-dark)" style={{ flexShrink: 0, marginTop: '2px' }} />
            <div>
              <strong>Caveat:</strong> Probabilities are model scores, not calibrated chances. Customer-base figures include customers the model trained on; the backtest uses held-out customers with real outcomes. Costs, success rate and months are assumptions.
            </div>
          </div>

          {/* Top Selected Customers Table + CSV Export */}
          <BorderedPanel
            title={`TOP SELECTED CUSTOMERS (${plan.customers.length} SHOWN OF ${plan.contacted} CONTACTED)`}
            subtitle="Ranked descending by expected net gain (only customers with expected_net > $0)"
          >
            <div style={{ display: 'flex', justifyContent: 'flex-end', marginBottom: '12px' }}>
              <OrangeButton
                size="sm"
                onClick={handleExportCsv}
                disabled={exporting || plan.contacted === 0}
              >
                <Download size={14} />
                <span>{exporting ? 'Exporting...' : `Download Full CSV (${plan.contacted})`}</span>
              </OrangeButton>
            </div>

            <DataTable
              columns={[
                { header: 'Customer ID', accessor: 'id' },
                {
                  header: 'Model Score',
                  render: (r) => `${(r.probability * 100).toFixed(1)}%`,
                },
                {
                  header: 'Monthly Charges',
                  render: (r) => `$${r.monthly_charges.toFixed(2)}`,
                },
                {
                  header: 'Expected Net Gain',
                  render: (r) => <strong>${r.expected_net.toFixed(2)}</strong>,
                },
              ]}
              data={plan.customers}
              keyField="id"
            />
          </BorderedPanel>
        </>
      )}
    </div>
  );
}
